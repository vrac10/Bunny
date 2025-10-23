import os
import json
import logging
import subprocess
import warnings
import base64
import zipfile
from io import BytesIO
from PIL import Image
import torch
import nltk
from modal import App, Image, Volume, Secret
from datasets import load_dataset
from tqdm import tqdm
from rouge_score import rouge_scorer
from bert_score import score as bert_score
from jiwer import cer, wer
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import numpy as np

# Download NLTK data
nltk.download("punkt")
nltk.download("wordnet")
nltk.download("punkt_tab")

# Create volumes for persistent storage
exp_volume = Volume.from_name("bunny4b-exp-vol", create_if_missing=True)

# Configure volume mounting points
VOLUME_CONFIG = {
    "/data": exp_volume,
}

CPU_IMAGE = (
    Image.debian_slim(python_version="3.11")
    .apt_install("git", "libmpich-dev", "libopenmpi-dev")
    .pip_install(
        "tqdm",
        "pillow",
        "transformers==4.45.0",
        "datasets",
        "huggingface_hub",
        "nltk",
        "rouge_score",
        "bert_score",
        "jiwer",
        "scikit-learn",
        "tqdm",
        "mpi4py",
    )
    .run_commands(
        "pip3 install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu118"
    )
)

BUNNY_GPU_IMAGE = (
    Image.from_registry(
        "nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04", add_python="3.10"
    )
    .env({"DEBIAN_FRONTEND": "noninteractive", "TZ": "UTC"})
    .run_commands("ln -fs /usr/share/zoneinfo/UTC /etc/localtime")
    .apt_install(
        "git",
        "build-essential",
        "clang",
        "libgl1-mesa-glx",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libxrender-dev",
        "libfontconfig1",
        "libfreetype6",
        "libopenmpi-dev",
        "openmpi-bin",
        "scons",
        "libmpich-dev",
        "libopenmpi-dev",
    )
    .run_commands("pip install --upgrade pip")
    .run_commands(
        "pip3 install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu118"
    )
    # .pip_install(
    #     "torch==2.7.0",
    #     "torchvision",
    #     extra_index_url="https://download.pytorch.org/whl/cu118",
    # )
    .pip_install(
        "transformers==4.45.0",
        "datasets",
        "accelerate",
        "peft",
        "trl",
        "wandb",
        "huggingface_hub",
        "bitsandbytes",
        "qwen-vl-utils",
        "opencv-python-headless",
        "deepspeed",
        "pillow",
        "huggingface_hub[hf_transfer]==0.26.2",
        "pyyaml",
        "packaging",
        "nltk",
        "rouge_score",
        "bert_score",
        "jiwer",
        "scikit-learn",
        "tqdm",
        "mpi4py",
    )
    .run_commands(
        "pip install -U xformers --index-url https://download.pytorch.org/whl/cu118"
    )
    .run_commands("git clone https://github.com/skullcrushr11/Bunny.git")
    .run_commands("cd Bunny && pip install -e .")
)

# Time constants
HOURS = 60 * 60
MINUTES = 60

SINGLE_GPU_CONFIG = os.environ.get("SINGLE_GPU_CONFIG", "a100-80gb:1")
DOUBLE_GPU_CONFIG = os.environ.get("GPU_CONFIG", "a100-80gb:2")
QUAD_GPU_CONFIG = os.environ.get("QUAD_GPU_CONFIG", "a100-80gb:4")
OCTA_GPU_CONFIG = os.environ.get("OCTA_GPU_CONFIG", "a100-80gb:8")
A10_GPU_CONFIG = os.environ.get("A10_GPU_CONFIG", "A10G:1")
L4_GPU_CONFIG = os.environ.get("L4_GPU_CONFIG", "L4:1")

app = App("bunny-trainer")
huggingface_secret = Secret.from_name("huggingface-secret")
wandb_secret = Secret.from_name("wandb-secret")


@app.function(image=CPU_IMAGE, volumes=VOLUME_CONFIG, secrets=[huggingface_secret])
def download_models():
    """Download phi-1.5, SigLIP, and pretrained Bunny model"""
    from huggingface_hub import snapshot_download
    import os

    os.makedirs("/data/models", exist_ok=True)
    os.makedirs("/data/checkpoints-pretrain", exist_ok=True)

    phi_path = "/data/models/phi-1_5"
    print("Downloading phi-1.5 model...")
    snapshot_download(
        repo_id="microsoft/phi-1_5", local_dir=phi_path, local_dir_use_symlinks=False
    )

    siglip_path = "/data/models/siglip-so400m-patch14-384"
    print("Downloading SigLIP model...")
    snapshot_download(
        repo_id="google/siglip-so400m-patch14-384",
        local_dir=siglip_path,
        local_dir_use_symlinks=False,
    )

    bunny_path = "/data/checkpoints-pretrain/bunny-phi-1_5-pretrain"
    print("Downloading pretrained Bunny model...")
    snapshot_download(
        repo_id="BoyaWu10/bunny-pretrain-phi-1.5-siglip",
        local_dir=bunny_path,
        local_dir_use_symlinks=False,
    )

    exp_volume.commit()
    return {"status": "completed", "model_paths": [phi_path, siglip_path, bunny_path]}


@app.function(
    image=CPU_IMAGE,
    volumes=VOLUME_CONFIG,
    timeout=24 * HOURS,
    secrets=[huggingface_secret, wandb_secret, Secret.from_dotenv()],
)
def data_prep_bunny(
    dataset_source=None,
    hf_dataset_id=None,
    data_dir="/data/data/finetune",
    image_folder="/data/data/finetune/images",
    max_samples=10,
):
    """Prepare and upload training data for Bunny from HuggingFace"""
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(image_folder, exist_ok=True)

    output_file = os.path.join(data_dir, "latex_ocr.json")
    formatted_data = []

    if dataset_source == "huggingface" and hf_dataset_id:
        # Download from HuggingFace
        print(f"Downloading dataset: {hf_dataset_id}")
        try:
            dataset = load_dataset(hf_dataset_id, split="train")
        except Exception as e:
            print(f"Error downloading dataset {hf_dataset_id}: {e}")
            raise

        # Debug: Print dataset structure
        print("Dataset features:", dataset.features)
        print(
            "First item:",
            {
                k: str(v)[:50] + "..." if isinstance(v, str) else type(v)
                for k, v in dataset[0].items()
            },
        )

        # Process dataset
        for i in range(min(int(max_samples), len(dataset))):
            item = dataset[i]
            if not isinstance(item, dict):
                print(f"Skipping item {i}: Item is not a dictionary, got {type(item)}")
                continue

            # Extract image and text
            image = item.get("image")
            text = item.get("text", "")
            if not image or not text:
                print(
                    f"Skipping item {i}: Missing image or text (image: {type(image)}, text: {len(text)})"
                )
                continue

            # Save image
            image_path = os.path.join(image_folder, f"{i}.png")
            try:
                image.save(image_path)
                print(f"Saved image {i} to {image_path}")
            except Exception as e:
                print(f"Error saving image for item {i}: {e}")
                continue

            formatted_data.append(
                {
                    "id": f"latex_ocr_{i}",
                    "image": os.path.join("data/finetune/images", f"{i}.png"),
                    "conversations": [
                        {
                            "from": "human",
                            "value": "<image>Using LaTeX to perform OCR on the image.",
                        },
                        {"from": "gpt", "value": text},
                    ],
                }
            )
    else:
        raise ValueError(
            "Must specify dataset_source as 'huggingface' with hf_dataset_id"
        )

    # Write formatted data to JSON
    with open(output_file, "w") as f:
        json.dump(formatted_data, f, indent=2)

    print(f"Successfully prepared {len(formatted_data)} samples in {output_file}")
    exp_volume.commit()

    return {
        "status": "completed",
        "data_dir": data_dir,
        "num_samples": len(formatted_data),
    }


@app.function(
    image=BUNNY_GPU_IMAGE,
    gpu=SINGLE_GPU_CONFIG,
    volumes=VOLUME_CONFIG,
    timeout=24 * HOURS,
    secrets=[huggingface_secret, wandb_secret, Secret.from_dotenv()],
)
def train_bunny(
    data_path="/data/finetune/latex_ocr.json",
    image_folder="/",
    model_name_or_path="/data/models/phi-1_5",
    vision_tower="/data/models/siglip-so400m-patch14-384",
    pretrain_mm_mlp_adapter="/data/checkpoints-pretrain/bunny-phi-1_5-pretrain/mm_projector.bin",
    output_dir="/data/checkpoints-phi-1.5/bunny-lora-phi-1_5_train3",
    num_train_epochs=50,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lora_r=128,
    lora_alpha=256,
    mm_projector_lr=2e-5,
):
    """Fine-tune Bunny model with LoRA"""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    logger = logging.getLogger(__name__)

    # Patch transformers trainer for torch 2.6 compatibility
    trainer_file = "/usr/local/lib/python3.10/dist-packages/transformers/trainer.py"
    if os.path.exists(trainer_file):
        with open(trainer_file, "r") as f:
            content = f.read()
        content = content.replace(
            "checkpoint_rng_state = torch.load(rng_file)",
            "checkpoint_rng_state = torch.load(rng_file, weights_only=False)",
        )
        with open(trainer_file, "w") as f:
            f.write(content)
        print("Patched transformers/trainer.py successfully")

    # Configure torch settings
    torch.serialization.add_safe_globals(["numpy.core.multiarray._reconstruct"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"TF32 enabled: {torch.backends.cuda.matmul.allow_tf32}")

    # Ensure data exists
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Training data not found at {data_path}. Run data_prep_bunny first."
        )

    os.makedirs(output_dir, exist_ok=True)

    # Fine-tuning command
    command = [
        "python",
        "/data/Bunny/bunny/train/train.py",
        "--tf32",
        "False",
        "--bf16",
        "True",
        "--fp16",
        "False",
        "--lora_enable",
        "True",
        "--lora_r",
        str(lora_r),
        "--lora_alpha",
        str(lora_alpha),
        "--mm_projector_lr",
        str(mm_projector_lr),
        "--deepspeed",
        "/data/Bunny/script/deepspeed/zero3.json",
        "--model_name_or_path",
        model_name_or_path,
        "--model_type",
        "phi-1.5",
        "--version",
        "bunny",
        "--data_path",
        data_path,
        "--image_folder",
        image_folder,
        "--vision_tower",
        vision_tower,
        "--pretrain_mm_mlp_adapter",
        pretrain_mm_mlp_adapter,
        "--mm_projector_type",
        "mlp2x_gelu",
        "--image_aspect_ratio",
        "pad",
        "--group_by_modality_length",
        "False",
        "--output_dir",
        output_dir,
        "--num_train_epochs",
        str(num_train_epochs),
        "--per_device_train_batch_size",
        str(per_device_train_batch_size),
        "--per_device_eval_batch_size",
        str(per_device_eval_batch_size),
        "--gradient_accumulation_steps",
        str(gradient_accumulation_steps),
        "--evaluation_strategy",
        "no",
        "--save_strategy",
        "steps",
        "--save_steps",
        "500",
        "--save_total_limit",
        "1",
        "--learning_rate",
        str(learning_rate),
        "--weight_decay",
        "0.",
        "--warmup_ratio",
        "0.03",
        "--lr_scheduler_type",
        "cosine",
        "--logging_steps",
        "1",
        "--model_max_length",
        "2048",
        "--gradient_checkpointing",
        "True",
        "--dataloader_num_workers",
        "2",
        "--lazy_preprocess",
        "True",
        "--report_to",
        "wandb" if os.environ.get("WANDB_API_KEY") else "none",
    ]

    # Log command for debugging
    with open(f"{output_dir}/command.txt", "w") as f:
        f.write(" ".join(command))

    logger.info(f"Starting training with command: {' '.join(command)}")

    # Run training
    try:
        with open(f"{output_dir}/log.txt", "w") as log_file:
            subprocess.run(
                command, stdout=log_file, stderr=subprocess.STDOUT, check=True
            )

        logger.info(
            f"Fine-tuning completed successfully. Checkpoints saved in {output_dir}"
        )
        exp_volume.commit()

        return {
            "status": "completed",
            "checkpoint_dir": output_dir,
            "model_type": "phi-1.5",
        }

    except subprocess.CalledProcessError as e:
        logger.error(f"Training failed with return code {e.returncode}")
        if os.path.exists(f"{output_dir}/log.txt"):
            with open(f"{output_dir}/log.txt", "r") as f:
                error_log = f.read()
            logger.error(f"Error log: {error_log}")
        raise


@app.function(
    image=BUNNY_GPU_IMAGE,
    gpu=SINGLE_GPU_CONFIG,
    volumes=VOLUME_CONFIG,
    timeout=24 * HOURS,
    secrets=[huggingface_secret, wandb_secret, Secret.from_dotenv()],
)
def inference_bunny(
    image_data: str,
    model_path="/data/checkpoints-phi-1.5/bunny-lora-phi-1_5_train3",
    model_base="/data/models/phi-1_5",
    model_type="phi-1.5",
):
    """Run inference using trained Bunny model"""
    from bunny.model.builder import load_pretrained_model
    from bunny.util.mm_utils import process_images, get_model_name_from_path
    from PIL import Image

    warnings.filterwarnings("ignore")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run train_bunny first."
        )

    print("Loading Bunny model...")
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path,
        model_base,
        get_model_name_from_path(model_path),
        model_type,
        device=device,
    )
    print("Model loaded successfully.")

    # Process input image
    if image_data.startswith("data:image"):
        header, encoded = image_data.split(",", 1)
        image_bytes = base64.b64decode(encoded)
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    else:
        if not os.path.exists(image_data):
            raise FileNotFoundError(f"Image file not found: {image_data}")
        image = Image.open(image_data).convert("RGB")

    # Text prompt
    text = "<image>Perform LaTeX OCR on the image."
    text_chunks = [tokenizer(chunk).input_ids for chunk in text.split("<image>")]

    image_token_id = -200
    try:
        tokenizer_special_tokens = tokenizer.all_special_ids
        print(f"Tokenizer special tokens: {tokenizer_special_tokens}")
    except AttributeError:
        print("Could not retrieve special tokens; using default image_token_id=-200")

    input_ids = (
        torch.tensor(
            text_chunks[0] + [image_token_id] + text_chunks[1][1:], dtype=torch.long
        )
        .unsqueeze(0)
        .to(device)
    )

    # Process image
    image_tensor = process_images([image], image_processor, model.config).to(
        dtype=torch.float16, device=device
    )

    # Generate output
    print("Generating OCR output...")
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            images=image_tensor,
            max_new_tokens=512,
            use_cache=True,
            repetition_penalty=1.0,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.pad_token_id,
        )[0]

    result = tokenizer.decode(
        output_ids[input_ids.shape[1] :], skip_special_tokens=True
    ).strip()
    print(f"OCR Result: {result}")

    return {"status": "success", "ocr_result": result, "model_path": model_path}


@app.function(
    image=BUNNY_GPU_IMAGE,
    gpu=SINGLE_GPU_CONFIG,
    volumes=VOLUME_CONFIG,
    timeout=24 * HOURS,
    secrets=[huggingface_secret, wandb_secret, Secret.from_dotenv()],
)
def eval_bunny(
    model_path="/data/checkpoints-phi-1.5/bunny-lora-phi-1_5",
    model_base="/data/models/phi-1_5",
    model_type="phi-1.5",
    dataset_path="/data/finetune/latex_ocr.json",
    image_folder="/data",
    num_eval_examples=10,
):
    """Evaluate trained Bunny model"""
    import os
    import json
    import logging
    import numpy as np
    import torch
    from tqdm import tqdm
    from PIL import Image

    import nltk
    from nltk.translate.bleu_score import sentence_bleu
    from rouge_score import rouge_scorer
    from bert_score import score as bert_score
    from sklearn.metrics import precision_recall_fscore_support

    from jiwer import wer, cer  # for Word Error Rate and Character Error Rate

    from bunny.model.builder import load_pretrained_model
    from bunny.util.mm_utils import process_images, get_model_name_from_path

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    nltk.download("punkt_tab")
    results_dir = "/data/eval_results"
    os.makedirs(results_dir, exist_ok=True)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run train_bunny first."
        )
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Run data_prep_bunny first."
        )

    # Load model
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path,
        model_base,
        get_model_name_from_path(model_path),
        model_type,
        device="cuda",
    )

    # Load dataset
    with open(dataset_path, "r") as f:
        dataset = json.load(f)
    num_eval_examples = int(num_eval_examples)
    dataset = dataset[:num_eval_examples]
    predictions = []
    references = []
    prompt = "Perform LaTeX OCR on the image."
    image_token_id = -200

    # Evaluate on dataset
    for item in tqdm(dataset, desc="Evaluating"):
        image_name = item.get("image", "")
        image_path = os.path.join(image_folder, image_name)
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            continue

        # Extract ground truth
        conversations = item.get("conversations", [])
        ground_truth = ""
        for conv in conversations:
            if conv.get("from") == "gpt":
                ground_truth = conv.get("value", "").strip()
                break
        if not ground_truth:
            print(f"No ground truth found for {image_name}")
            continue

        # Prepare input
        text = f"<image>{prompt}"
        text_chunks = [tokenizer(chunk).input_ids for chunk in text.split("<image>")]
        input_ids = (
            torch.tensor(
                text_chunks[0] + [image_token_id] + text_chunks[1][1:], dtype=torch.long
            )
            .unsqueeze(0)
            .to("cuda")
        )

        # Load and process image
        try:
            image = Image.open(image_path).convert("RGB")
            image_tensor = process_images([image], image_processor, model.config).to(
                dtype=torch.float16, device="cuda"
            )
        except Exception as e:
            print(f"Error processing image {image_name}: {e}")
            continue

        # Generate output
        try:
            output_ids = model.generate(
                input_ids=input_ids,
                images=image_tensor,
                max_new_tokens=512,
                use_cache=True,
                repetition_penalty=1.0,
                do_sample=False,
                temperature=0.0,
                pad_token_id=tokenizer.pad_token_id,
            )[0]
            predicted = tokenizer.decode(
                output_ids[input_ids.shape[1] :], skip_special_tokens=True
            ).strip()
        except Exception as e:
            print(f"Error generating for {image_name}: {e}")
            continue

        predictions.append(predicted)
        references.append(ground_truth)

    # Compute metrics
    if not predictions:
        logger.error("No valid predictions generated.")
        return {"status": "failed", "reason": "No valid predictions generated"}

    # BLEU
    bleu_scores = []
    for pred, ref in zip(predictions, references):
        pred_tokens = nltk.word_tokenize(pred)
        ref_tokens = nltk.word_tokenize(ref)
        try:
            bleu = nltk.translate.bleu_score.sentence_bleu(
                [ref_tokens], pred_tokens, weights=(0.25, 0.25, 0.25, 0.25)
            )
            bleu_scores.append(bleu)
        except Exception as e:
            print(f"BLEU score error for {pred}: {e}")
            bleu_scores.append(0.0)
    avg_bleu = np.mean(bleu_scores) if bleu_scores else 0.0

    # ROUGE
    # ROUGE
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge_scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        for key in rouge_scores:
            rouge_scores[key].append(scores[key].fmeasure)
    avg_rouge = {key: np.mean(scores) for key, scores in rouge_scores.items()}

    # BERTScore
    try:
        bert_p, bert_r, bert_f1 = bert_score(
            predictions, references, lang="en", device="cuda", batch_size=8
        )
        avg_bert = {
            "precision": bert_p.mean().item(),
            "recall": bert_r.mean().item(),
            "f1": bert_f1.mean().item(),
        }
    except Exception as e:
        print(f"BERTScore error: {e}")
        avg_bert = {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Precision, Recall, F1, Accuracy (token-level)
    all_pred_tokens = []
    all_ref_tokens = []
    exact_matches = []
    for pred, ref in zip(predictions, references):
        pred_tokens = pred.split()
        ref_tokens = ref.split()
        all_pred_tokens.extend(pred_tokens)
        all_ref_tokens.extend(ref_tokens)
        exact_matches.append(pred.strip() == ref.strip())

    try:
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_ref_tokens, all_pred_tokens, average="micro"
        )
    except Exception as e:
        print(f"Precision/Recall/F1 error: {e}")
        precision, recall, f1 = 0.0, 0.0, 0.0
    accuracy = np.mean(exact_matches) if exact_matches else 0.0

    # CER and WER
    cer_scores = []
    wer_scores = []
    for pred, ref in zip(predictions, references):
        try:
            cer_scores.append(cer(ref, pred))
            wer_scores.append(wer(ref, pred))
        except Exception as e:
            print(f"CER/WER error for {pred}: {e}")
            cer_scores.append(1.0)
            wer_scores.append(1.0)
    avg_cer = np.mean(cer_scores) if cer_scores else 1.0
    avg_wer = np.mean(wer_scores) if wer_scores else 1.0

    # Save results
    results = {
        "BLEU": avg_bleu,
        "ROUGE": avg_rouge,
        "BERTScore": avg_bert,
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "Accuracy": float(accuracy),
        "CER": avg_cer,
        "WER": avg_wer,
    }
    results_file = os.path.join(results_dir, "evaluation_results.json")
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Evaluation completed. Results saved to {results_file}")
    exp_volume.commit()

    # Print results
    print("\nEvaluation Results:")
    print(f"BLEU: {avg_bleu:.4f}")
    print(f"ROUGE-1 F1: {avg_rouge['rouge1']:.4f}")
    print(f"ROUGE-2 F1: {avg_rouge['rouge2']:.4f}")
    print(f"ROUGE-L F1: {avg_rouge['rougeL']:.4f}")
    print(f"BERTScore Precision: {avg_bert['precision']:.4f}")
    print(f"BERTScore Recall: {avg_bert['recall']:.4f}")
    print(f"BERTScore F1: {avg_bert['f1']:.4f}")
    print(f"Token-Level Precision: {precision:.4f}")
    print(f"Token-Level Recall: {recall:.4f}")
    print(f"Token-Level F1: {f1:.4f}")
    print(f"Accuracy (Exact Match): {accuracy:.4f}")
    print(f"CER: {avg_cer:.4f}")
    print(f"WER: {avg_wer:.4f}")

    return {"status": "completed", "results": results, "results_file": results_file}


@app.function(
    image=BUNNY_GPU_IMAGE,
    gpu=SINGLE_GPU_CONFIG,
    volumes=VOLUME_CONFIG,
    timeout=24 * HOURS,
    secrets=[huggingface_secret, wandb_secret, Secret.from_dotenv()],
)
def pretrain_bunny():
    """Pretrain Bunny multimodal projector"""
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Define paths
    PRETRAIN_DATA_PATH = "/data/pretrain/data.json"  # Add your pretrain data here
    OUTPUT_DIR = "/data/checkpoints-pretrain/bunny-phi-1_5-pretrain-custom"

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Check if pretrain data exists
    if not os.path.exists(PRETRAIN_DATA_PATH):
        logger.warning(
            f"Pretrain data not found at {PRETRAIN_DATA_PATH}. Skipping pretraining."
        )
        return {"status": "skipped", "reason": "No pretrain data found"}

    logger.info("Pretraining placeholder - implement your pretraining logic here")

    exp_volume.commit()
    return {"status": "completed", "output_dir": OUTPUT_DIR}


@app.local_entrypoint()
def main(
    dataset_source: str = None,
    local_path: str = None,
    hf_dataset_id: str = None,
    image_data: str = None,
    max_samples: int = 10,
    num_train_epochs: int = 15,
    per_device_train_batch_size: int = 4,
    per_device_eval_batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 2e-4,
    lora_r: int = 128,
    lora_alpha: int = 256,
    mm_projector_lr: float = 2e-5,
    num_eval_examples: int = 10,
):
    """Example usage of the Bunny training pipeline"""
    print("Bunny Modal Training Pipeline")
    print("Available functions:")
    print("1. download_models() - Download Bunny models and weights")
    print("2. data_prep_bunny() - Prepare training data")
    print("3. train_bunny() - Fine-tune Bunny model")
    print("4. inference_bunny(image_data) - Run inference")
    print("5. eval_bunny() - Evaluate model")
    print("6. pretrain_bunny() - Pretrain multimodal projector (placeholder)")

    # Download models
    download_result = download_models.remote()
    print(f"Download result: {download_result}")

    # Prepare data
    data_result = data_prep_bunny.remote(
        dataset_source=dataset_source,
        local_path=local_path,
        hf_dataset_id=hf_dataset_id,
        max_samples=max_samples,
    )
    print(f"Data preparation result: {data_result}")

    # Train model
    train_result = train_bunny.remote(
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        mm_projector_lr=mm_projector_lr,
    )
    print(f"Training result: {train_result}")

    # Run inference if image_data is provided
    if image_data:
        inference_result = inference_bunny.remote(image_data=image_data)
        print(f"Inference result: {inference_result}")

    # Evaluate model
    eval_result = eval_bunny.remote(num_eval_examples=num_eval_examples)
    print(f"Evaluation result: {eval_result}")


@app.function(image=BUNNY_GPU_IMAGE, gpu=SINGLE_GPU_CONFIG, volumes=VOLUME_CONFIG)
def setup_bunny_in_volume():
    import os
    import subprocess

    bunny_dir = "/data/Bunny"
    if not os.path.exists(bunny_dir):
        print(f"Cloning Bunny to {bunny_dir}")
        subprocess.run(
            ["git", "clone", "https://github.com/adithya-s-k/Bunny", bunny_dir],
            check=True,
        )
        print("Installing Bunny in editable mode")
        subprocess.run(["pip", "install", "-e", bunny_dir], check=True)
    else:
        print(f"Bunny already exists at {bunny_dir}")
    return {"status": "completed", "bunny_dir": bunny_dir}


@app.function(image=BUNNY_GPU_IMAGE, volumes=VOLUME_CONFIG)
def download_test_image():
    """Download single test image from Arveity/Testing_inference dataset"""
    from datasets import load_dataset
    import os
    from PIL import Image

    test_image_dir = "/data/test_image"
    os.makedirs(test_image_dir, exist_ok=True)
    output_path = os.path.join(test_image_dir, "test_image.png")

    print("Downloading test dataset: Arveity/Testing_inference")
    try:
        dataset = load_dataset("Arveity/Testing_inference", split="train")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        raise

    # Debug dataset structure
    print("Dataset features:", dataset.features)
    print(
        "First item:",
        {
            k: str(v)[:50] + "..." if isinstance(v, str) else type(v)
            for k, v in dataset[0].items()
        },
    )

    # Extract and save the image
    if len(dataset) == 0:
        raise ValueError("Dataset is empty")

    item = dataset[0]
    image = item.get("image")
    if not image:
        raise ValueError("No image found in dataset item")

    try:
        image.save(output_path)
        print(f"Saved test image to {output_path}")
    except Exception as e:
        print(f"Error saving image: {e}")
        raise

    exp_volume.commit()
    return {"status": "completed", "image_path": output_path}


@app.function(image=BUNNY_GPU_IMAGE, gpu=SINGLE_GPU_CONFIG, volumes=VOLUME_CONFIG)
def inference_bunny_pretrained(
    image_data: str = "/data/test_image/test_image.png",
    model_path: str = "/data/checkpoints-pretrain/bunny-phi-1_5-pretrain",
    model_base: str = "/data/models/phi-1_5",
    model_type: str = "phi-1.5",
    vision_tower: str = "/data/models/siglip-so400m-patch14-384",
):
    """Run inference using pretrained Bunny model"""
    from bunny.model.builder import load_pretrained_model
    from bunny.util.mm_utils import process_images, get_model_name_from_path
    from PIL import Image
    import torch
    import warnings
    import os

    warnings.filterwarnings("ignore")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path not found: {model_path}")
    if not os.path.exists(os.path.join(model_path, "mm_projector.bin")):
        raise FileNotFoundError(f"mm_projector.bin not found in {model_path}")

    print(f"Loading pretrained Bunny model with vision tower: {vision_tower}")
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=model_path,
        model_base=model_base,
        model_name=get_model_name_from_path(model_path),
        model_type=model_type,
        device=device,
    )
    print("Model loaded successfully.")

    # Process input image
    if not os.path.exists(image_data):
        raise FileNotFoundError(f"Image file not found: {image_data}")
    image = Image.open(image_data).convert("RGB")

    # Text prompt
    text = "<image>Perform LaTeX OCR on the image."
    text_chunks = [tokenizer(chunk).input_ids for chunk in text.split("<image>")]

    image_token_id = -200
    try:
        tokenizer_special_tokens = tokenizer.all_special_ids
        print(f"Tokenizer special tokens: {tokenizer_special_tokens}")
    except AttributeError:
        print("Could not retrieve special tokens; using default image_token_id=-200")

    input_ids = (
        torch.tensor(
            text_chunks[0] + [image_token_id] + text_chunks[1][1:], dtype=torch.long
        )
        .unsqueeze(0)
        .to(device)
    )

    # Process image
    image_tensor = process_images([image], image_processor, model.config).to(
        dtype=torch.float16, device=device
    )

    # Generate output
    print("Generating OCR output...")
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            images=image_tensor,
            max_new_tokens=512,
            use_cache=True,
            repetition_penalty=2.0,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.pad_token_id,
        )[0]

    result = tokenizer.decode(
        output_ids[input_ids.shape[1] :], skip_special_tokens=True
    ).strip()
    print(f"OCR Result: {result}")

    return {"status": "success", "ocr_result": result, "model_path": model_path}

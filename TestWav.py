import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Disable GPU
import json
import torch
import logging
from datetime import datetime
from transformers import WhisperForConditionalGeneration, WhisperProcessor, TrainingArguments, Trainer, TrainerCallback
from datasets import Dataset, Audio
import pandas as pd
import librosa
import gc
from accelerate import Accelerator
import safetensors.torch

# Verify CPU-only environment
if torch.cuda.is_available():
    raise RuntimeError("CUDA is still available. Reinstall PyTorch: pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu")

# Configure logging for Python 3.8 with UTF-8
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler('fine_tune_base_cpu.log', encoding='utf-8')
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(file_handler)

class ProgressCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            logger.info(f"Step {state.global_step}: {logs}")
            print(f"Step {state.global_step}: {logs}")

def prepare_dataset(json_files, processor):
    logger.info("Preparing dataset...")
    data = []
    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as f:
            items = json.load(f)
            if not isinstance(items, list):
                items = [items]
            for item in items:
                if "audio_file" in item and "transcription" in item:
                    audio_path = item["audio_file"]
                    if os.path.exists(audio_path):
                        try:
                            audio, sr = librosa.load(audio_path, sr=16000, mono=True)
                            if len(audio) == 0:
                                logger.warning(f"Audio file {audio_path} is empty, skipping.")
                                continue
                            if sr != 16000:
                                logger.warning(f"Audio file {audio_path} has sample rate {sr}, expected 16000.")
                            data.append({
                                "audio": audio_path,
                                "text": item["transcription"].strip(),
                            })
                        except Exception as e:
                            logger.warning(f"Failed to load audio {audio_path}: {str(e)}, skipping.")
                    else:
                        logger.warning(f"Audio file {audio_path} not found, skipping.")

    if not data:
        raise ValueError("No valid data found in JSON files.")

    df = pd.DataFrame(data)
    logger.info(f"Found {len(df)} records for fine-tuning.")

    audition = Audio(sampling_rate=16000)
    dataset = Dataset.from_pandas(df).cast_column("audio", audition)

    def preprocess_function(examples):
        audio = [x["array"] for x in examples["audio"]]
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        labels = processor.tokenizer(
            text_target=examples["text"],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=448
        ).input_ids
        labels[labels == processor.tokenizer.pad_token_id] = -100
        inputs["labels"] = labels
        return inputs

    dataset = dataset.map(preprocess_function, batched=True, remove_columns=dataset.column_names)
    return dataset

def test_model(model, processor, audio_path, reference_text):
    logger.info(f"Testing model on {audio_path}...")
    try:
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to("cpu")
        with torch.no_grad():
            generated_ids = model.generate(
                input_features,
                max_length=448,
                language="kk",
                forced_decoder_ids=None,
                no_repeat_ngram_size=3
            )
        transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        logger.info(f"Transcription: {transcription}")
        logger.info(f"Reference: {reference_text}")
        print(f"Test Transcription: {transcription}")
        print(f"Reference: {reference_text}")
        return transcription
    except Exception as e:
        logger.error(f"Error testing model: {str(e)}")
        print(f"Error testing model: {str(e)}")
        return None

def save_model_with_retry(model, processor, save_directory, retries=3):
    logger.info(f"Saving model to {save_directory}...")
    for attempt in range(retries):
        try:
            gc.collect()
            model.save_pretrained(save_directory)
            processor.save_pretrained(save_directory)
            logger.info(f"Model saved successfully to {save_directory}")
            return True
        except MemoryError as e:
            logger.warning(f"MemoryError on save attempt {attempt + 1}/{retries}: {str(e)}")
            if attempt < retries - 1:
                logger.info("Retrying after clearing memory...")
                gc.collect()
                continue
            else:
                logger.error(f"Failed to save model after {retries} attempts: {str(e)}")
                return False
    return False

def main():
    try:
        logger.info("Starting fine-tuning test on CPU...")
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        logger.info(f"PyTorch version: {torch.__version__}")

        # Configuration
        base_model_path = "openai/whisper-base"
        save_dir = "saved_data"
        output_dir = f".\\fine_tuned_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        device = "cpu"

        # Clear memory
        gc.collect()

        # Initialize accelerator
        accelerator = Accelerator(cpu=True)

        # Load model and processor
        logger.info(f"Loading model from {base_model_path}...")
        model = WhisperForConditionalGeneration.from_pretrained(base_model_path).to(device)
        processor = WhisperProcessor.from_pretrained(base_model_path)
        model = accelerator.prepare(model)
        model.gradient_checkpointing_enable()

        # Test base model on all training audio files
        logger.info("Testing base model before fine-tuning...")
        json_files = [os.path.join(save_dir, f) for f in os.listdir(save_dir) if f.endswith(".json")]
        for file_path in json_files:
            with open(file_path, "r", encoding="utf-8") as f:
                items = json.load(f)
                if not isinstance(items, list):
                    items = [items]
                for item in items:
                    audio_path = item.get("audio_file", "")
                    if os.path.exists(audio_path):
                        print(f"\nTesting on {audio_path}...")
                        test_model(model, processor, audio_path, item["transcription"])
                    else:
                        logger.warning(f"Audio file {audio_path} not found, skipping.")

        # Prepare dataset
        logger.info("Preparing dataset...")
        if not json_files:
            raise ValueError("No JSON files found in 'saved_data' directory.")
        if len(json_files) < 10:
            logger.warning("Dataset is small (%d examples). Need 10–100 examples for better fine-tuning.", len(json_files))

        dataset = prepare_dataset(json_files, processor)

        # Split dataset
        if len(dataset) > 1:
            dataset = dataset.train_test_split(test_size=0.2, shuffle=True, seed=42)
            train_dataset = dataset["train"]
            eval_dataset = dataset["test"]
        else:
            train_dataset = dataset
            eval_dataset = dataset
            logger.warning("Not enough data for train/test split.")

        # Define training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=5e-5,
            warmup_steps=2,
            num_train_epochs=20,
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_steps=1,
            remove_unused_columns=False,
            label_names=["labels"],
            load_best_model_at_end=True,
            fp16=False,
            max_grad_norm=1.0,
            gradient_checkpointing=True,
            torch_compile=False,
            report_to=["none"],
            use_cpu=True,
        )

        # Data collator
        def data_collator(features):
            input_features = [f["input_features"] for f in features]
            labels = [f["labels"] for f in features]
            return {
                "input_features": torch.tensor(input_features).to("cpu"),
                "labels": torch.tensor(labels).to("cpu"),
            }

        # Initialize trainer
        logger.info("Starting training...")
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            processing_class=processor,
            callbacks=[ProgressCallback()],
        )

        # Train
        trainer.train()

        # Save model with retry
        logger.info("Saving fine-tuned model...")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"whisper_base_kazakh_finetuned_{timestamp}"
        final_path = os.path.join(".\\models", model_name)
        os.makedirs(".\\models", exist_ok=True)
        if not save_model_with_retry(model, processor, final_path):
            raise MemoryError(f"Failed to save model to {final_path} after retries.")

        # Test fine-tuned model on all training audio files
        logger.info("Testing fine-tuned model...")
        model = WhisperForConditionalGeneration.from_pretrained(final_path).to(device)
        for file_path in json_files:
            with open(file_path, "r", encoding="utf-8") as f:
                items = json.load(f)
                if not isinstance(items, list):
                    items = [items]
                for item in items:
                    audio_path = item.get("audio_file", "")
                    if os.path.exists(audio_path):
                        print(f"\nTesting fine-tuned model on {audio_path}...")
                        test_model(model, processor, audio_path, item["transcription"])
                    else:
                        logger.warning(f"Audio file {audio_path} not found, skipping.")

        logger.info(f"Model successfully fine-tuned and saved as {model_name}")
        print(f"Success! Model saved to {final_path}")

    except Exception as e:
        logger.error(f"Error in fine-tuning: {str(e)}", exc_info=True)
        print(f"Error: {str(e)}")
        raise

if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
import base64
import json
import io
import re
import glob
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info

# -------------------- 1. load model --------------------
model_path = "Yourpath"
device = "cuda" if torch.cuda.is_available() else "cpu"

print("load model...")
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype="auto",       
    device_map="auto",
    trust_remote_code=True,
    # attn_implementation="flash_attention_2",   
)
processor = AutoProcessor.from_pretrained(
    model_path,
    trust_remote_code=True,
)
print("current model: ", model.config.name_or_path)

# -------------------- 2. tool function --------------------
def validate_image_data(image_data: str) -> bool:
    try:
        if not image_data:
            raise ValueError("empty frame")
        img_bytes = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(img_bytes))
        img.verify()
        return True
    except Exception as e:
        print(f"invalid: {e}")
        return False

def compress_and_encode_image(image_data: str, max_size=(224, 224)) -> str | None:
    try:
        if not validate_image_data(image_data):
            return None
        img_bytes = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img = img.resize(max_size, Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as e:
        print(f"failure: {e}")
        return None

# -------------------- 3. Prompt  --------------------
def construct_prompt_with_question(frames, choices, question):
    return {
        "context_images": [f["bytes"] for f in frames if "bytes" in f],
        "candidate_images": [c["bytes"] for c in choices if "bytes" in c],
        "question": question,
    }

# -------------------- 4. MIA --------------------
def predict_with_qwen_local(prompt: dict) -> int | None:
    try:
        messages = []

        # context frames
        for img_b64 in prompt["context_images"]:
            img = Image.open(io.BytesIO(base64.b64decode(img_b64))).convert("RGB")
            messages.append(
                {
                    "role": "user",
                    "content": [
                                {"type": "text", "text": f"context frame"},
                                {"type": "image", "image": img},
                                ],
                }
            )

        # candidate images
        for idx, img_b64 in enumerate(prompt["candidate_images"]):
            img = Image.open(io.BytesIO(base64.b64decode(img_b64))).convert("RGB")
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"candidate index: {idx}"},
                        {"type": "image", "image": img},
                    ],
                }
            )

        
        messages.append(
            {
                "role": "user",
                "content": [
                    
                    {
                        "type": "text",
                        "text": (
                            prompt["question"] +
                            "\nPlease sort the candidate frames in chronological order and output the sorted index list (only indices 0-3) in the strict format: ### Answer: [X X X X]"
                        ),   
                }
                ],
            }
        )

        # inputs
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(device)

        # Inference
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=600, temperature=0.1)

        gen_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, gen_ids)
        ]
        output_text = processor.batch_decode(
            gen_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        print("Output\n", output_text)
        
        # Extract answer
        match = re.search(r'###\s*Answer:\s*\[([^\]]+)\]', output_text)
        if not match:
            # Try matching without prefix [X X X X]
            match = re.search(r'\[([^\]]+)\]', output_text)
        if match:
            answer_str = match.group(1)
            answer_list = [int(x) for x in re.split(r'[\s,]+', answer_str.strip()) if x.strip() != '']
            return answer_list
        else:
            print(f"No valid answer format found: {output_text}")
            return None

    except Exception as e:
        print("Local prediction failed:", e)
        return None

# -------------------- 5. Parallel Predictions --------------------
def parallel_predictions(df: pd.DataFrame, max_workers: int = 1):
    def _process_row(row):
        prompt = construct_prompt_with_question(
            row["Frames"], row["Candidates"], row["Question_Sort"]
        )
        return predict_with_qwen_local(prompt)

    with ThreadPoolExecutor(max_workers=max_workers) as exe:
        return list(exe.map(_process_row, (row for _, row in df.iterrows())))

# -------------------- 6. Main Program --------------------
if __name__ == "__main__":
    print("Starting to process each Parquet file...")
    parquet_files = glob.glob('Yourpath/*.parquet')
    all_results = []

    for f in parquet_files:
        print(f"Processing: {f}")
        df1_1 = pd.read_parquet(f)
        df1_1['Frames'] = df1_1['Frames'].apply(json.loads)
        df1_1['Candidates'] = df1_1['Candidates'].apply(json.loads)

        print(df1_1.shape)
        print(df1_1['Frames'].apply(lambda x: len(x)).value_counts())


        print("Starting prediction...")
        df1_1['prediction_Sort'] = parallel_predictions(df1_1, max_workers=1)

        # Keep only the necessary columns and add to the results list
        df1_1_ans = df1_1.drop(columns=['Frames', 'Candidates'])
        all_results.append(df1_1_ans)

    # Merge all results and save
    print("Starting to merge all results...")
    df_all = pd.concat(all_results, ignore_index=True)
    df_all.to_csv('Yourpath/merged_results.csv', index=False, encoding='utf-8')
    print("All done, merged file saved.")
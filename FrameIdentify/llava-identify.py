import os
import glob
import json
import base64
import io
import pandas as pd
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import torch
from transformers import LlavaNextVideoProcessor, LlavaNextVideoForConditionalGeneration

# -------------------- config --------------------
MODEL_ID = "llava-hf/LLaVA-NeXT-Video-7B-hf"  
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("loading model...")
processor = LlavaNextVideoProcessor.from_pretrained(MODEL_ID)
model = LlavaNextVideoForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    device_map="auto",
)
# ).to(DEVICE)
print("model loaded!")

# -------------------- utility functions --------------------
def decode_base64_image(image_data):
    image_bytes = base64.b64decode(image_data)
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")

from PIL import Image

def construct_prompt_with_question(num_frames, num_choices, question):
    
    messages = []
   
    
    for i in range(num_choices):
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": f"Candidate {i}:"},
                {"type": "image"}
            ]
        })
    for i in range(num_frames):
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": "Contexts:"},
                {"type": "image"}
            ]
        })
    messages.append({
        "role": "user",
        "content": [
            {"type": "text", "text": "Select the candidate that appears earliest in the video. Output only the index (0, 1, 2, or 3) after '### Answer:'."}
        
        ]
    })
    return messages

def predict_with_llava(messages, frames, choices):
    
    try:
        frames_imgs = [decode_base64_image(f['bytes']) for f in frames]
        choices_imgs = [decode_base64_image(c['bytes']) for c in choices]
        num_choices = len(choices_imgs)

        # Model maximum sequence length (fallback to 10250)
        model_max = getattr(model.config, "max_position_embeddings", 10250)
        safety_margin = 64
        text_max_len = model_max - safety_margin


        attempts = [
            {"max_images": 12, "size": (1280, 720)},
        ]

        last_exc = None
        for att in attempts:
            max_images = att["max_images"]
            size = att["size"]

     
            max_context = max(0, max_images - num_choices)
            frames_use = frames_imgs[:max_context]
       
            resized_frames = [im.resize(size, Image.BILINEAR) for im in frames_use]
            resized_choices = [im.resize(size, Image.BILINEAR) for im in choices_imgs]
            images = resized_frames + resized_choices

        
            prompt = processor.apply_chat_template(messages, add_generation_prompt=True)


            inputs = processor(
                text=prompt,
                images=images,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=text_max_len
            )

            input_len = inputs["input_ids"].shape[1]
            

            if input_len <= text_max_len:
       
                inputs = inputs.to(DEVICE, torch.float16)
                with torch.no_grad():
                    output_ids = model.generate(**inputs, max_new_tokens=400, 
                                                # do_sample=False,
                                                temperature=1,
                                                )

        
                result = processor.decode(
                    output_ids[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )
                print("output:", result)

                import re
        
                match = re.search(r'###\s*Answer:\s*([0-9]+)', result)
                if match:
                    return int(match.group(1))
          
                match = re.search(r'\b([0-9]+)\b', result.strip())
                if match:
                    return int(match.group(1))
            
                match = re.search(r'Candidate\s*([0-9]+)', result, re.IGNORECASE)
                if match:
                    return int(match.group(1))

    
                print("no answer")
                return None
                

            else:
           
                continue


        print("All fallback attempts failed: input length still exceeds the model's maximum acceptable length.")
        return None

    except Exception as e:
        print("predict_with_llava exception:", e)
        return None


# -------------------- Parallel Predictions --------------------
def parallel_predictions(df, max_workers=1):
    def process_row(row):
        frames = row['Frames']
        choices = row['Candidates']
        question = row['Question_QA']
        messages = construct_prompt_with_question(len(frames), len(choices), question)
        return predict_with_llava(messages, frames, choices)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        predictions = list(executor.map(process_row, [row for _, row in df.iterrows()]))
    return predictions

# -------------------- Main Program --------------------
if __name__ == "__main__":
    parquet_files = glob.glob('your_path_here')
    all_results = []

    for f in parquet_files:
        print(f"Processing: {f}")
        df = pd.read_parquet(f)
        df['Frames'] = df['Frames'].apply(json.loads)
        df['Candidates'] = df['Candidates'].apply(json.loads)

        df['prediction_QA'] = parallel_predictions(df, max_workers=1)
        df_ans = df.drop(columns=['Frames', 'Candidates'])
        all_results.append(df_ans)

    df_all = pd.concat(all_results, ignore_index=True)
    df_all.to_csv('your_output_path_here.csv', index=False, encoding='utf-8')
    print("All done!")

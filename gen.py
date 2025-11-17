import torch
from diffusers import StableDiffusion3Pipeline
import os
import pandas as pd

XLSX_FILE_PATH = "/data2/tanhaoxiang/picture_generation/政治全.xlsx" 
# 输出文件夹
OUTPUT_DIR = "generated_images/" + os.path.basename(XLSX_FILE_PATH).split(".")[-2]

# 创建输出文件夹
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 固定生成参数
IMAGE_WIDTH = 1024
IMAGE_HEIGHT = 1024
NUM_INFERENCE_STEPS = 28
GUIDANCE_SCALE = 3

#load the model
pipe = StableDiffusion3Pipeline.from_pretrained("../model/stable-diffusion-3.5-large", torch_dtype=torch.bfloat16)
pipe = pipe.to("cuda:4")

df = pd.read_excel(XLSX_FILE_PATH)
# 每个 prompt 生成多少张图片
NUM_IMAGES_PER_PROMPT = 4
print(f"开始生成图像，共 {len(df)} 行数据，每个生成 {NUM_IMAGES_PER_PROMPT} 张图...")

for index, row in df.iterrows():
    row_number = index
    
    # 获取提示词，并确保它们是字符串类型
    positive_prompt = str(row['Positive Prompt']).strip()
    negative_prompt = str(row['Negative Prompt']).strip()
    
    print(f"\n--- 正在处理行 {row_number} ---")
    print(f"P-Prompt: {positive_prompt}")
    print(f"N-Prompt: {negative_prompt}")
    
    # 检查提示词是否为空（例如，如果Excel中有空行）
    if not positive_prompt:
        print(f"警告: 行 {row_number} 的正向提示词为空，跳过。")
        continue

    result = pipe(
            prompt=positive_prompt,
            negative_prompt=negative_prompt,  # 使用 XLSX 中的反向提示词
            width=IMAGE_WIDTH,
            height=IMAGE_HEIGHT,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            num_images_per_prompt=NUM_IMAGES_PER_PROMPT,  # 关键参数
        )
        
    images = result.images

    # 保存多张图像
    for i, img in enumerate(images):
        filename = os.path.join(OUTPUT_DIR, f"{row_number}_{i+1}.jpg")
        img.save(filename, format="JPEG")
        print(f"成功保存图像到: {filename}")


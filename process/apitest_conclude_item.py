import json
import time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from openai import OpenAI

# 初始化OpenAI客户端
client = OpenAI(api_key="", base_url="https://api.deepseek.com")



# 至多12个解释
def get_explanation_list(item_id, csv_file_path):
    # 读取CSV文件
    df = pd.read_csv(csv_file_path)

    # 根据user_id筛选对应用户的所有记录
    item_explanations = df[df['item_id'] == item_id]['Explanation'].tolist()

    # 构建返回格式
    explanations_str = "Explanations as follows :\n"

    # 遍历所有解释并按要求格式化（最多12个）
    for i, explanation in enumerate(item_explanations, start=1):
        if i > 12:  # 限制最多12条解释
            break
        explanations_str += f'- Explanation {i}: "{explanation}"\n'

    return explanations_str


# 定义一个处理单个用户的函数，生成总结
def process_item_summary(item_id, csv_file_path):
    explanation_str = get_explanation_list(item_id, csv_file_path)
    explanation_str_safe=json.dumps(explanation_str)
    try:
        # 获取OpenAI的总结回答
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{
                "role": "system",
                # "content": "You will see a series of \"explanation\" summaries that describe what a user liked and disliked about several movies he(she) has watched. Each explanation reflects the user's opinion about a different movie. Based on all the explanations, please summarize the user's overall likes and dislikes about the movies in general. Separate the likes and dislikes clearly. Provide your answer in a single line, no longer than 100 words."
                # "content": "You will see a series of explanation summaries that describe what users liked and disliked about a specific movie. Each explanation reflects a different user's opinion about the movie. Based on all the explanations, please summarize the movie's overall strengths and weaknesses. Separate the movie's strengths  and movie's weaknesses  clearly, and provide a concise list for each. The strengths should highlight what most users appreciated about the movie, and the weaknesses should focus on common issues or criticisms that users pointed out. Please keep your summary under 100 words."
                "content": "You will see a series of explanation summaries that describe what users liked and disliked about a specific establishment. Each explanation reflects a different user's opinion about the establishment. Based on all the explanations, please summarize the establishment's overall strengths and weaknesses. Separate the establishment's strengths and establishment's weaknesses clearly, and provide a concise list for each. The strengths should highlight what most users appreciated about the establishment, and the weaknesses should focus on common issues or criticisms that users pointed out. Please keep your summary under 100 words."
            },
            {
                "role": "user",
                "content": explanation_str_safe
            }],
            stream=False
        )

        # 返回用户总结
        return item_id, response.choices[0].message.content
    except Exception as e:
        print(f"Error processing item {item_id}: {e}")
        time.sleep(60)  # 发生错误时稍作等待
        return item_id, ""  # 返回空字符串表示错误


# 写入结果到新的CSV文件
def write_results_to_csv(results, output_file):
    # 将结果转换为DataFrame
    results_df = pd.DataFrame(results, columns=['item_id', 'conclusion'])

    # 将结果写入CSV
    results_df.to_csv(output_file, index=False, mode='w', header=True)


# 主函数，处理所有用户的总结
def generate_item_summaries(csv_file_path, output_file):
    df = pd.read_csv(csv_file_path)
    item_ids = df['item_id'].unique()  # 获取所有唯一的用户ID


    # 存储处理结果
    results = []

    # 创建一个线程池，最多8个线程并行处理
    with ThreadPoolExecutor(max_workers=54) as executor:
        # 使用tqdm显示进度条
        future_to_item = {executor.submit(process_item_summary, item_id, csv_file_path): item_id for item_id in item_ids}
        for future in tqdm(as_completed(future_to_item), total=len(item_ids), desc="Processing items"):
            item_id, conclusion = future.result()
            results.append([item_id, conclusion])

    # 写入最终结果到CSV文件
    write_results_to_csv(results, output_file)
    print(f"All item summaries have been processed and saved to {output_file}")

for i in range(4,5):
    # 调用主函数并指定输入输出文件路径
    csv_file_path = f"train{i}.csv"  # 输入的CSV文件路径
    output_file = f"train{i}_item_text.csv"  # 输出的CSV文件路径
    print(f"train{i}_processing!")
    generate_item_summaries(csv_file_path, output_file)

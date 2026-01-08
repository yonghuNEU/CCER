import json
import time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from openai import OpenAI

client = OpenAI(api_key="", base_url="https://api.deepseek.com")

def get_explanation_list(item_id, csv_file_path):
    df = pd.read_csv(csv_file_path)

    item_explanations = df[df['item_id'] == item_id]['Explanation'].tolist()

    explanations_str = "Explanations as follows :\n"

    for i, explanation in enumerate(item_explanations, start=1):
        if i > 12: 
            break
        explanations_str += f'- Explanation {i}: "{explanation}"\n'

    return explanations_str

def process_item_summary(item_id, csv_file_path):
    explanation_str = get_explanation_list(item_id, csv_file_path)
    explanation_str_safe=json.dumps(explanation_str)
    try:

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

        return item_id, response.choices[0].message.content
    except Exception as e:
        print(f"Error processing item {item_id}: {e}")
        time.sleep(60)  
        return item_id, "" 


def write_results_to_csv(results, output_file):
    results_df = pd.DataFrame(results, columns=['item_id', 'conclusion'])

    results_df.to_csv(output_file, index=False, mode='w', header=True)



def generate_item_summaries(csv_file_path, output_file):
    df = pd.read_csv(csv_file_path)
    item_ids = df['item_id'].unique()



    results = []

    with ThreadPoolExecutor(max_workers=54) as executor:
        future_to_item = {executor.submit(process_item_summary, item_id, csv_file_path): item_id for item_id in item_ids}
        for future in tqdm(as_completed(future_to_item), total=len(item_ids), desc="Processing items"):
            item_id, conclusion = future.result()
            results.append([item_id, conclusion])

    write_results_to_csv(results, output_file)
    print(f"All item summaries have been processed and saved to {output_file}")

for i in range(4,5):
    csv_file_path = f"train{i}.csv"  
    output_file = f"train{i}_item_text.csv"  
    print(f"train{i}_processing!")
    generate_item_summaries(csv_file_path, output_file)


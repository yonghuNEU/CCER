import numpy as np
from bert_score.scorer import BERTScorer
import argparse
import pickle
import json
import concurrent.futures
from openai import OpenAI
from bart_score import BARTScorer
client = OpenAI(api_key="", base_url="https://api.deepseek.com")
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="amazon", help="amazon, yelp or google")
args = parser.parse_args()

with open("system_prompt.txt", "r") as f:
    system_prompt = f.read()

class MetricScore:
    def __init__(self):
        print(f"dataset: {args.dataset}")
        self.pred_input_path = (f"/root/autodl-tmp/Casual_COT_LLM-base_ER/code/explainer/data/{args.dataset}/model_param/tst_predictions.pkl")
        self.ref_input_path = f"/root/autodl-tmp/Casual_COT_LLM-base_ER/code/explainer/data/{args.dataset}/model_param/tst_references.pkl"

        with open(self.pred_input_path, "rb") as f:
            self.data = pickle.load(f)
        with open(self.ref_input_path, "rb") as f:
            self.ref_data = pickle.load(f)

    def get_score(self):
        scores = {}
        (
            bert_precison,
            bert_recall,
            bert_f1,
            bert_precison_std,
            bert_recall_std,
            bert_f1_std,
        ) = BERT_score(self.data, self.ref_data)
        tokens_predict = [s.split() for s in self.data]
        gpt_score, gpt_std = get_gpt_score(self.data, self.ref_data)
        bart_score, bart_score_std = BART_score(self.data, self.ref_data)        
        usr, _ = unique_sentence_percent(tokens_predict)
        scores["gpt_score"] = gpt_score
        scores["bert_precision"] = bert_precison
        scores["bert_recall"] = bert_recall
        scores["bert_f1"] = bert_f1
        scores["usr"] = usr
        scores["gpt_std"] = gpt_std
        scores["bert_precision_std"] = bert_precison_std
        scores["bert_recall_std"] = bert_recall_std
        scores["bert_f1_std"] = bert_f1_std
        scores["bart_score"] = bart_score
        scores["bart_score_std"] = bart_score_std        
        return scores

    def print_score(self):
        scores = self.get_score()
        output_lines = []

        # 构造打印信息
        output_lines.append(f"dataset: {args.dataset}")
        output_lines.append("Explanability Evaluation Metrics:")
        output_lines.append(f"gpt_score: {scores['gpt_score']:.4f}")
        output_lines.append(f"bert_precision: {scores['bert_precision']:.4f}")
        output_lines.append(f"bert_recall: {scores['bert_recall']:.4f}")
        output_lines.append(f"bert_f1: {scores['bert_f1']:.4f}")
        output_lines.append(f"bart_score:{scores['bart_score']:.4f}")
        output_lines.append(f"usr: {scores['usr']:.4f}")
        output_lines.append("-" * 30)
        output_lines.append("Standard Deviation:")
        output_lines.append(f"gpt_score_std: {scores['gpt_std']:.4f}")
        output_lines.append(f"bert_precision_std: {scores['bert_precision_std']:.4f}")
        output_lines.append(f"bert_recall_std: {scores['bert_recall_std']:.4f}")
        output_lines.append(f"bert_f1_std: {scores['bert_f1_std']:.4f}")
        output_lines.append(f"bart_score_std: {scores['bart_score_std']:.4f}")
        # 打印到控制台
        for line in output_lines:
            print(line)

        # 写入到文件 metric.txt
        with open(f"/root/autodl-tmp/Casual_COT_LLM-base_ER/code/explainer/data/{args.dataset}/model_param/metric.txt", "w") as file:
            for line in output_lines:
                file.write(line + "\n")


def two_seq_same(sa, sb):
    if len(sa) != len(sb):
        return False
    for wa, wb in zip(sa, sb):
        if wa != wb:
            return False
    return True
def unique_sentence_percent(sequence_batch):
    unique_seq_set = set()
    for seq in sequence_batch:
        seq_str = " ".join(seq)  # 将单词列表转为字符串
        unique_seq_set.add(seq_str)
    return len(unique_seq_set) / len(sequence_batch), len(unique_seq_set)

def BERT_score(predictions, references):
    scorer = BERTScorer(model_type="roberta-large", lang="en", rescale_with_baseline=True)
    P, R, F1 = scorer.score(predictions, references)
    return (
        P.mean().item(),
        R.mean().item(),
        F1.mean().item(),
        P.std().item(),
        R.std().item(),
        F1.std().item()
    )
def get_gpt_response(prompt):
    completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        model="deepseek-chat",
    )
    response = completion.choices[0].message.content
    return float(response)


def get_gpt_score(predictions, references):
    prompts = []
    for i in range(len(predictions)):
        prompt = {
            "prediction": predictions[i],
            "reference": references[i],
        }
        prompts.append(json.dumps(prompt))

    with concurrent.futures.ThreadPoolExecutor(max_workers=100) as executor:
        results = list(executor.map(get_gpt_response, prompts))

    return np.mean(results), np.std(results)
def BART_score(predictions, references):
    bart_scorer = BARTScorer(device='cuda:0')
    scores = []
    for i in range(len(predictions)):
        batch_pred = predictions[i:i+4]
        batch_ref = references[i:i+4]
        batch_scores = bart_scorer.score(batch_pred, batch_ref, batch_size=4)
        scores.extend(batch_scores)
    return np.mean(scores), np.std(scores)

def BLEURT_score(predictions, references):
    bleurt_ops = score.create_bleurt_ops()
    scores = []
    for ref, pred in tqdm(zip(references, predictions), total=len(references), desc="Computing BLEURT scores"):
        ref_tensor = tf.constant([ref])
        pred_tensor = tf.constant([pred])
        bleurt_out = bleurt_ops(references=ref_tensor, candidates=pred_tensor)
        scores.append(bleurt_out["predictions"][0])
    return np.mean(scores), np.std(scores)
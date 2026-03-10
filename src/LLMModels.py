
import torch
import transformers
# import openai
from transformers import AutoModelForCausalLM
from vllm import LLM, SamplingParams

c

import requests
import json
import os

class QWQ_API:
    def __init__(self, args):
        self.args = args
        self.api_url = "http://localhost:12344/v1/chat/completions" 
        self.api_key = "EMPTY" # args.api_key

        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        os.environ["DASHSCOPE_API_KEY"] = "EMPTY"
        os.environ["DASHSCOPE_API_BASE"] = "http://localhost:12344/v1"

    def qa(self, prompt):
        if isinstance(prompt, list):   # batch
            result = []
            for p in prompt:
                payload = {
                    "model": "QwQ-32B", # self.args.model_name,
                    "messages": [{"role": "user", "content": p}],
                    "temperature": self.args.temperature,
                    "max_tokens": self.args.max_generated_tokens,
                    "top_p": self.args.top_p,
                }
                r = requests.post(self.api_url, headers=self.headers, json=payload)
                result.append(r.json())
        else:
            payload = {
                "model": "QwQ-32B", # self.args.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.args.temperature,
                "max_tokens": self.args.max_generated_tokens,
                "top_p": self.args.top_p
            }

            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=200
            )
            result = response.json()

        # ---- parse results ----
        if isinstance(prompt, list):
            answers = []
            for sample in result:
                # print(sample)
                try:
                    text = sample["choices"][0]["message"]["content"]
                    text = text.replace("\n", " ").replace("\t", " ")
                except:
                    print("Error in response:", sample)
                    print(sample)
                    raise ValueError("Error in API response")
                answers.append(text)
            return answers
        else:
            text = result["choices"][0]["message"]["content"]
            text = text.replace("\n", " ").replace("\t", " ")
            return text



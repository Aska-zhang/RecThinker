from typing import List
from tqdm import tqdm
import requests
import json

DEFAULT_URL = "http://localhost:12345/v1/chat/completions"#
DEFAULT_MODEL_NAME = "QwQ-32B"
DEFAULT_MODEL_PATH = "path/QWQ-32B" 


class API_LLM:
    def __init__(
        # self, base_url: str = DEFAULT_URL, model_name: str = DEFAULT_MODEL_NAME, model_path: str = DEFAULT_MODEL_PATH
        self, base_url = DEFAULT_URL, model_name = DEFAULT_MODEL_NAME, model_path = DEFAULT_MODEL_PATH
    ):
        self.base_url = base_url
        self.model_name = model_name
        self.model_path = model_path
        self.headers = {"Content-Type": "application/json"}

        if not self._check_vllm_deployment():
            self._start_vllm_server()

    def _start_vllm_server(self):
        import subprocess
        import os
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

        command = f'CUDA_VISIBLE_DEVICES=0,1,2,3 python -m vllm.entrypoints.openai.api_server \
                        --port 12345 \
                        --model {self.model_path} \
                        --tokenizer {self.model_path} \
                        --served-model-name "QwQ-32B" \
                        --dtype "auto" \
                        --tensor-parallel-size 4 \
                        --gpu-memory-utilization 0.95 \
                        --trust-remote-code \
                        --max-model-len 32768 \
                        --enable-auto-tool-choice \
                        --tool-call-parser hermes'
        print("Starting vLLM server, please wait...")
        subprocess.run(command, shell=True)

    def _check_vllm_deployment(self):
        import warnings

        try:
            response = requests.post(
                self.base_url,
                headers=self.headers,
                json={
                    "model": self.model_name,
                    "messages": [
                        {"role": "user", "content": "Hello"},
                    ],
                    "max_tokens": 4,
                },
            )
            if response.status_code == 200:
                return True
            else:
                warnings.warn(f"vLLM server returned a non-200 status code: {response.status_code}")
                return False
        except requests.ConnectionError:
            warnings.warn(
                "Unable to connect to vLLM server. Please ensure the server is running and the URL is correct."
            )
            return False
        except Exception as e:
            warnings.warn(f"An error occurred while checking vLLM deployment: {str(e)}")
            return False



if __name__ == "__main__":
    llm = API_LLM()

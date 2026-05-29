import os
import time

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from dotenv import load_dotenv

from openai import OpenAI

load_dotenv()




class Phi3Wrapper:
    def __init__(self, model_name: str):
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="cuda",
            torch_dtype="auto",
            trust_remote_code=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.generation_args = {
            "max_new_tokens": 500,
            "return_full_text": False,
            "temperature": 1.0,
            "do_sample": False,
        }
        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
        )

    def __call__(self, history: list):
        output = self.pipe(history, **self.generation_args)
        return output[0]["generated_text"]



class OpenAIWrapper:
    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model = model_name
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def __call__(self, history: list):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=history,
            temperature=0.7,
        )
        return response.choices[0].message.content


def llm_factory(model_name: str):
    # default fallback
    if not model_name:
        model_name = "gpt-4o-mini"

    if model_name == "gpt-4o-mini":
        return OpenAIWrapper("gpt-4o-mini")
    elif model_name == "phi3":
        return Phi3Wrapper("microsoft/Phi-3.5-mini-instruct")
   
    else:
        raise ValueError(f"Model {model_name} not supported")

if __name__ == "__main__":
    llm = llm_factory(os.getenv("MODEL_NAME", ""))
    print(f"Model in use: {os.getenv('MODEL_NAME', '')}")

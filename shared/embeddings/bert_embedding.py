from transformers import AutoTokenizer, AutoModel
import torch


class BertEmbedder:

    def __init__(self):

        self.tokenizer = AutoTokenizer.from_pretrained(
            "bert-base-uncased"
        )

        self.model = AutoModel.from_pretrained(
            "bert-base-uncased"
        )

    def encode(self, text):

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        with torch.no_grad():
            outputs = self.model(**inputs)

        embedding = outputs.last_hidden_state

        return inputs, embedding
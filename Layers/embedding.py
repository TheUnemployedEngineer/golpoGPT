import torch 
import  torch.nn as nn 

class EmbeddingLayer(nn.Module):
    def __init__(self,vocab_size=8192,embedding_dim=256):
        super().__init__()

        self.vocab_size=vocab_size
        self.embedding_dim=embedding_dim

        #initialization of embedding matrix 
        self.embedding=nn.Embedding(num_embeddings=self.vocab_size,embedding_dim=self.embedding_dim)
    

    def forward(self,token_ids):
       return self.embedding(token_ids)


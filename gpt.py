import torch
from typing import List, Tuple, Dict
import torch.nn as nn
import torch.optim as optim
import os
import pickle

# more learning notes & information: https://www.perplexity.ai/search/what-is-torch-manuelseed-kFEiFqxySPK5W2.hqkD1HA

class Solution:
    # for generating batches of data for training
    def batch_loader(self, raw_dataset: str, context_length: int, batch_size: int) -> Tuple[List[List[str]]]:
        torch.manual_seed(0)
        words = raw_dataset.split()
        # vector of indices, batch_size long
        start_indices = torch.randint(low=0, high=len(raw_dataset) - context_length, size=(batch_size,))
        X = []
        Y = []
        for idx in start_indices:
            X.append(words[idx:idx+context_length])
            Y.append(words[idx+1:idx+context_length+1])
        return X, Y
    
    def generate(self, model, new_tokens: int, context: torch.Tensor, context_length: int, int_to_vocab: dict) -> str:
        model.eval()
        res = []
        # context is BxT
        with torch.no_grad():
            for i in range(new_tokens):
                # Crop context if too long
                if context.size(1) > context_length:
                    context = context[:, -context_length:]
                
                # Get model predictions (logits)
                logits = model(context)  # B, T, V
                
                # Get probabilities for the last token
                last_logits = logits[:, -1, :]  # B, V
                probabilities = torch.softmax(last_logits, dim=-1)
                
                # Sample next token
                next_token = torch.multinomial(probabilities, num_samples=1)  # B, 1
                
                # Append to context
                context = torch.cat((context, next_token), dim=1)  # B, T+1
                
                # Add to result
                res.append(int_to_vocab[next_token.item()])
        
        return ''.join(res)  # Join without spaces for character-level generation


    # my notes (understanding of self-attention):
    
    # strength/affinity of two words is the relationship between two words input sentence
    # self-attention layers comes up with a TxT tensor of attention weights
    # each row is the attention weights for the i-th word in the input sentence
    # each column is the attention weights for the j-th word in the input sentence
    # the strength/affinity of two words is the attention weight at i, j
    # that learned TxT tensor can then be mulitplied against the embeddings (TxC)
    # C is the embedding dimension

    # the attention matrix is formed through using softmax over the dot product of the query and key vectors
    # softmax is used to normalize the attention weights to sum to 1 (just for constraining like relu, etc.)
    # dot product is used to measure the similarity between the query and key vectors, if not similar, i.e. 
    # perpendicular/orthogonal, the dot product will be close to 0
    # query vectors represent what the current token is looking for
    # key vectors represent what the current token is providing
    # QK^T is the dot product of the query and key vectors, shows if a query of a token is similar to a key of another token
    # get TxT scores by multiplying the query (TxA) & key (AxT) vectors
    # TxT scores are then multiplied by the value (TxA) vectors and not just the input embeddings
    # dividing by sqrt(A) is a normalization step to prevent the scores from exploding or vanishing
    # A is attention_dim, which is the dimension of the query and key vectors
    # In the TxT matrix, tokens only attend to tokens before it, and the ones in the future are masked out (0)
    # To get K, V, and Q, we use linear layers (W_q, W_k, W_v) to project the input embeddings (TxC) into (TxA)
    # these weights are learned during training

class SingleHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, attention_dim: int):
        # embed_dim and attention_dim are usually the same
        super().__init__()
        torch.manual_seed(0)
        # in linear layers, the weights are learned during training, no biases are used (slightly better results)
        # shape of weights matrices are CxA (embed_dim, attention_dim) as TxC . CxA => TxA
        self.get_keys = nn.Linear(embed_dim, attention_dim, bias=False)
        self.get_values = nn.Linear(embed_dim, attention_dim, bias=False)
        self.get_queries = nn.Linear(embed_dim, attention_dim, bias=False)

    def forward(self, input_embeddings: torch.Tensor) -> torch.Tensor:
        # B is batch size, T is tokensequence length, A is attention dimension
        keys = self.get_keys(input_embeddings) # B, T, A
        values = self.get_values(input_embeddings) # B, T, A
        queries = self.get_queries(input_embeddings) # B, T, A

        scores = queries @ torch.transpose(keys, 2, 1) # B, T, T
        B, T, A = keys.shape
        scores = scores / A ** 0.5 # normalize the scores to prevent them from exploding or vanishing

        pre_mask = torch.tril(torch.ones(T, T))
        mask = pre_mask == 0
        scores = scores.masked_fill(mask, float("-inf"))
        scores = nn.functional.softmax(scores, dim=2) # B, T, T
        transformed_values = scores @ values # B, T, A
        return torch.round(transformed_values, decimals=4)


# my notes (understanding of multi-head attention):

# multi-head attention is when self-attention is applied to the input embeddings multiple times in parallel
# each head will learn a different representation of the input embeddings
# the heads are then concatenated and projected into the output dimension
# the output is then passed to the next layer
# this allows the model to attend to different parts of the input sequence
# and to learn different representations of the input sequence
# if A is attention_dim, and there are H heads, then each head will have an attention_dim/H dimension
# therefore A should be divisible by H, i.e. attention_dim % num_heads == 0
# number of total parameters is the same
# each head specializes in a different grammar/linguistic feature

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, attention_dim: int, num_heads: int):
        super().__init__()
        torch.manual_seed(0)
        # need to use module list instead of a list to allow for proper initialization
        self.heads = nn.ModuleList([SingleHeadAttention(embed_dim, attention_dim // num_heads) for _ in range(num_heads)]) 
        self.project = nn.Linear(embed_dim, embed_dim)

    def forward(self, input_embeddings: torch.Tensor) -> torch.Tensor:
        # head.forward(input_embeddings) and head() are the same
        # each element in this list is a tensor of shape (B, T, A/H) 
        head_outputs = [head(input_embeddings) for head in self.heads] 
        cat_head_outputs = torch.cat(head_outputs, dim=2) # B, T, A
        return torch.round(cat_head_outputs, decimals=4)
        # whether A = C or not, cat_head_outputs goes through a final projection layer with a learned weights matrix
        # to get to the B, T, C dimension (as well as for fusing the final results)
    
        


# add/skip/residual connections are used to help mitigate the vanishing/exploding gradient problem through addition
# e.g x + f(x) where f(x) is a layer, and x is the input to the layer, i.e. go through layer and add input at the end

# layer normalization (recenter data around mean) is used to help stabilize & speed up the training process
# it is essentially every data point x, turned into x-mean/std, then scaled by gamma, and shifted by beta
# gamma and beta are learned during training
# gamma and beta are the same shape as x, and are used to scale and shift the data

# feed forward layers are vanilla neural networks with linear layers, relu activation and dropout (disable some neurons)
# e.g. MLP - bunch of linear layers with neurons in between, that are actiavted through relu, and dropout (prevents overfitting)

# final layer is a linear layer that projects the output of the last layer to the vocabulary size, which is 
# then passed through a softmax to get the probabilities of the next token

# order is embeddings -> normalizaton -> MHSA -> add/skip/residual -> normalizaton -> feed forward -> add/skip/residual
# layer normalization -> linear layer -> softmax (after transformer block) 

class VanillaNeuralNetwork(nn.Module):
        def __init__(self, model_dim: int):
            super().__init__()
            torch.manual_seed(0)
            self.up_projection = nn.Linear(model_dim, model_dim * 4)
            self.relu = nn.ReLU()
            self.down_projection = nn.Linear(model_dim * 4, model_dim)
            self.dropout = nn.Dropout(0.2) # using p = 0.2
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            torch.manual_seed(0)
            return self.dropout(self.down_projection(self.relu(self.up_projection(x))))

class TransformerBlock(nn.Module):
    def __init__(self, model_dim: int, num_heads: int):
        super().__init__()
        torch.manual_seed(0)
        self.mhsa = MultiHeadAttention(model_dim, model_dim, num_heads)
        self.first_ln = nn.LayerNorm(model_dim)
        self.second_ln = nn.LayerNorm(model_dim)
        self.feed_forward = VanillaNeuralNetwork(model_dim)
    
    def forward(self, input_embeddings: torch.Tensor) -> torch.Tensor:
        torch.manual_seed(0)
        first_part = input_embeddings + self.mhsa(self.first_ln(input_embeddings))
        second_part = first_part + self.feed_forward(self.second_ln(first_part))
        return torch.round(second_part, decimals=4)

# Two embedding layers - token embedding and position embedding
# Token embedding is a lookup table that maps each token to a feature vector (vocab_size, model_dim)
# Position embedding is a lookup table that maps each position (in context) to a feature vector (context_length, model_dim)
# Token embedding and position embedding are added together to get the input embeddings
# Input embeddings are then passed through the transformer blocks 
# Transformer block is repeated N times
# Token embedding and position embedding are learned during training

class GPT(nn.Module):
    def __init__(self, vocab_size: int, model_dim: int, num_heads: int, num_blocks: int, context_length: int):
        # context is B x T, where B is batch size and T is context length
        # context needs to be mapped to vocab size indices so that you can get prediction at the end
        # in reality, they are mapped to feature vectors, that can be looked up later (vocab_size, model_dim)
        # model return B x T x V, each V vector in T is a prediction for the next token - you have T predictions as
        # model predicts the next token for each position in context
        # e.g. context is 'with' -> model predicts 'great'
        # context is 'with great' -> model predicts 'power' and so on
        # this would be in the output of the model
        super().__init__()
        torch.manual_seed(0)
        self.token_embedding = nn.Embedding(vocab_size, model_dim)
        self.position_embedding = nn.Embedding(context_length, model_dim)
        self.context_length = context_length
        self.transformer_blocks = nn.Sequential()
        for i in range(num_blocks):
             self.transformer_blocks.append(TransformerBlock(model_dim, num_heads))
        self.final_ln = nn.LayerNorm(model_dim)
        self.final_linear_layer = nn.Linear(model_dim, vocab_size)
    
    def forward(self, context: torch.Tensor) -> torch.Tensor:
        B, T = context.shape
        token_embeds = self.token_embedding(context)
        position_embeds = self.position_embedding(torch.arange(T, device=context.device))
        input_embeds = token_embeds + position_embeds
        transformed = self.transformer_blocks(input_embeds)
        normalized = self.final_ln(transformed)
        logits = self.final_linear_layer(normalized)
        return logits


class Tokenizer:
    """Simple character-level tokenizer for training"""
    def __init__(self):
        self.vocab_to_int = {}
        self.int_to_vocab = {}
        self.vocab_size = 0
    
    def build_vocab(self, text: str):
        """Build vocabulary from text"""
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.vocab_to_int = {ch: i for i, ch in enumerate(chars)}
        self.int_to_vocab = {i: ch for i, ch in enumerate(chars)}
    
    def encode(self, text: str) -> List[int]:
        """Convert text to list of integers"""
        return [self.vocab_to_int[ch] for ch in text]
    
    def decode(self, tokens: List[int]) -> str:
        """Convert list of integers back to text"""
        return ''.join([self.int_to_vocab[token] for token in tokens])


class GPTTrainer:
    """Training class for the GPT model"""
    
    def __init__(self, model: GPT, tokenizer: Tokenizer, learning_rate: float = 1e-3):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
        
    def prepare_batch(self, text: str, context_length: int, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prepare training batch from text"""
        tokens = self.tokenizer.encode(text)
        
        # Generate random starting positions
        max_start = len(tokens) - context_length - 1
        if max_start <= 0:
            raise ValueError(f"Text too short. Need at least {context_length + 1} characters.")
        
        start_indices = torch.randint(0, max_start, (batch_size,))
        
        # Create input and target sequences
        X = torch.zeros(batch_size, context_length, dtype=torch.long)
        Y = torch.zeros(batch_size, context_length, dtype=torch.long)
        
        for i, start_idx in enumerate(start_indices):
            X[i] = torch.tensor(tokens[start_idx:start_idx + context_length])
            Y[i] = torch.tensor(tokens[start_idx + 1:start_idx + context_length + 1])
        
        return X, Y
    
    def train_step(self, X: torch.Tensor, Y: torch.Tensor) -> float:
        """Single training step"""
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        logits = self.model(X)  # Shape: (batch_size, context_length, vocab_size)
        
        # Reshape for loss calculation
        B, T, C = logits.shape
        logits = logits.view(B*T, C)
        targets = Y.view(B*T)
        
        # Calculate loss
        loss = self.criterion(logits, targets)
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def train(self, text: str, epochs: int = 100, batch_size: int = 32, 
              context_length: int = 64, print_every: int = 10):
        """Train the model on the provided text"""
        print(f"Starting training for {epochs} epochs...")
        print(f"Vocabulary size: {self.tokenizer.vocab_size}")
        print(f"Text length: {len(text)} characters")
        
        for epoch in range(epochs):
            try:
                X, Y = self.prepare_batch(text, context_length, batch_size)
                loss = self.train_step(X, Y)
                
                if epoch % print_every == 0:
                    print(f"Epoch {epoch}, Loss: {loss:.4f}")
                    
            except ValueError as e:
                print(f"Training error: {e}")
                break
        
        print("Training completed!")
    
    def save_model(self, filepath: str):
        """Save model and tokenizer"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'tokenizer': self.tokenizer
        }
        torch.save(checkpoint, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model and tokenizer"""
        checkpoint = torch.load(filepath)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.tokenizer = checkpoint['tokenizer']
        print(f"Model loaded from {filepath}")


def train_gpt_example():
    """Example training script"""
    
    # Sample training text (you can replace this with your own text)
    training_text = """
    The quick brown fox jumps over the lazy dog. This is a sample text for training our GPT model.
    Machine learning is fascinating and transformers are revolutionary. The attention mechanism allows
    models to focus on relevant parts of the input sequence. Training language models requires large
    datasets and computational resources. However, even small models can learn interesting patterns
    from text data. Natural language processing has advanced significantly with the introduction of
    transformer architectures. The self-attention mechanism is key to their success.
    """ * 10  # Repeat for more training data
    
    # Initialize tokenizer and build vocabulary
    tokenizer = Tokenizer()
    tokenizer.build_vocab(training_text)
    
    # Model hyperparameters
    vocab_size = tokenizer.vocab_size
    model_dim = 128
    num_heads = 8
    num_blocks = 4
    context_length = 64
    
    print(f"Model configuration:")
    print(f"- Vocabulary size: {vocab_size}")
    print(f"- Model dimension: {model_dim}")
    print(f"- Number of heads: {num_heads}")
    print(f"- Number of blocks: {num_blocks}")
    print(f"- Context length: {context_length}")
    
    # Initialize model
    model = GPT(vocab_size, model_dim, num_heads, num_blocks, context_length)
    trainer = GPTTrainer(model, tokenizer, learning_rate=1e-3)
    
    # Train the model
    trainer.train(
        text=training_text,
        epochs=200,
        batch_size=16,
        context_length=context_length,
        print_every=20
    )
    
    # Save the trained model
    trainer.save_model("trained_gpt.pth")
    
    # Test text generation
    print("\n" + "="*50)
    print("Testing text generation:")
    print("="*50)
    
    # Generate some text
    model.eval()
    with torch.no_grad():
        # Start with a seed text
        seed_text = "The quick brown"
        seed_tokens = tokenizer.encode(seed_text)
        
        # Pad or truncate to context length
        if len(seed_tokens) < context_length:
            seed_tokens += [0] * (context_length - len(seed_tokens))
        else:
            seed_tokens = seed_tokens[:context_length]
        
        context = torch.tensor(seed_tokens).unsqueeze(0)  # Add batch dimension
        
        # Generate new tokens
        solution = Solution()
        generated_text = solution.generate(
            model=model,
            new_tokens=50,
            context=context,
            context_length=context_length,
            int_to_vocab=tokenizer.int_to_vocab
        )
        
        print(f"Seed: '{seed_text}'")
        print(f"Generated: '{generated_text}'")


if __name__ == "__main__":
    train_gpt_example()
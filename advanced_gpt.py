import torch
import torch.nn as nn
import torch.optim as optim
import re
import json
import os
from typing import List, Dict, Tuple
from collections import Counter
import math

class AdvancedTokenizer:
    """Word-level tokenizer with subword support for better text generation"""
    
    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        self.word_to_int = {}
        self.int_to_word = {}
        self.word_counts = Counter()
        
        # Special tokens
        self.PAD_TOKEN = "<PAD>"
        self.UNK_TOKEN = "<UNK>"
        self.BOS_TOKEN = "<BOS>"  # Beginning of sequence
        self.EOS_TOKEN = "<EOS>"  # End of sequence
        
        # Reserve indices for special tokens
        self.special_tokens = [self.PAD_TOKEN, self.UNK_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]
        
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text"""
        # Remove excessive whitespace and normalize
        text = re.sub(r'\s+', ' ', text)
        # Keep punctuation but ensure spaces around it
        text = re.sub(r'([.!?;:,])', r' \1 ', text)
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def build_vocab(self, texts: List[str]):
        """Build vocabulary from list of texts"""
        print("Building vocabulary...")
        
        # Count all words
        for text in texts:
            clean_text = self.preprocess_text(text)
            words = clean_text.lower().split()
            self.word_counts.update(words)
        
        print(f"Found {len(self.word_counts)} unique words")
        
        # Get most common words (excluding special tokens)
        available_vocab = self.vocab_size - len(self.special_tokens)
        most_common = self.word_counts.most_common(available_vocab)
        
        # Build word to int mapping
        self.word_to_int = {}
        self.int_to_word = {}
        
        # Add special tokens first
        for i, token in enumerate(self.special_tokens):
            self.word_to_int[token] = i
            self.int_to_word[i] = token
        
        # Add common words
        for i, (word, count) in enumerate(most_common):
            idx = i + len(self.special_tokens)
            self.word_to_int[word] = idx
            self.int_to_word[idx] = word
        
        print(f"Built vocabulary of {len(self.word_to_int)} tokens")
        print(f"Coverage: {len(most_common)}/{len(self.word_counts)} words")
    
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Convert text to list of token IDs"""
        clean_text = self.preprocess_text(text)
        words = clean_text.lower().split()
        
        tokens = []
        if add_special_tokens:
            tokens.append(self.word_to_int[self.BOS_TOKEN])
        
        for word in words:
            if word in self.word_to_int:
                tokens.append(self.word_to_int[word])
            else:
                tokens.append(self.word_to_int[self.UNK_TOKEN])
        
        if add_special_tokens:
            tokens.append(self.word_to_int[self.EOS_TOKEN])
        
        return tokens
    
    def decode(self, tokens: List[int], skip_special: bool = True) -> str:
        """Convert token IDs back to text"""
        words = []
        for token in tokens:
            if token in self.int_to_word:
                word = self.int_to_word[token]
                if skip_special and word in self.special_tokens:
                    continue
                words.append(word)
        
        # Join words and clean up spacing around punctuation
        text = ' '.join(words)
        text = re.sub(r' ([.!?;:,])', r'\1', text)
        return text
    
    def get_vocab_size(self) -> int:
        return len(self.word_to_int)

class ImprovedGPT(nn.Module):
    """Enhanced GPT model with better architecture"""
    
    def __init__(self, vocab_size: int, model_dim: int = 512, num_heads: int = 8, 
                 num_blocks: int = 8, context_length: int = 256, dropout: float = 0.1):
        super().__init__()
        
        self.context_length = context_length
        self.model_dim = model_dim
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, model_dim)
        self.position_embedding = nn.Embedding(context_length, model_dim)
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(model_dim, num_heads, dropout) 
            for _ in range(num_blocks)
        ])
        
        # Output layers
        self.final_ln = nn.LayerNorm(model_dim)
        self.output_projection = nn.Linear(model_dim, vocab_size)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights properly"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        
        # Token and position embeddings
        token_embeds = self.token_embedding(x)  # (B, T, model_dim)
        pos_embeds = self.position_embedding(torch.arange(T, device=x.device))  # (T, model_dim)
        
        # Combine embeddings
        x = self.dropout(token_embeds + pos_embeds)
        
        # Pass through transformer blocks
        for block in self.transformer_blocks:
            x = block(x)
        
        # Final layer norm and projection
        x = self.final_ln(x)
        logits = self.output_projection(x)  # (B, T, vocab_size)
        
        return logits

class MultiHeadAttention(nn.Module):
    """Improved multi-head attention with better scaling"""
    
    def __init__(self, model_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert model_dim % num_heads == 0
        
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        
        self.q_linear = nn.Linear(model_dim, model_dim, bias=False)
        self.k_linear = nn.Linear(model_dim, model_dim, bias=False)
        self.v_linear = nn.Linear(model_dim, model_dim, bias=False)
        
        self.out_linear = nn.Linear(model_dim, model_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Scale factor for attention
        self.scale = 1.0 / math.sqrt(self.head_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        
        # Linear projections
        q = self.q_linear(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, num_heads, T, head_dim)
        k = self.k_linear(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_linear(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, num_heads, T, T)
        
        # Causal mask
        mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Apply softmax
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        out = torch.matmul(attn_weights, v)  # (B, num_heads, T, head_dim)
        
        # Concatenate heads
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, model_dim)
        
        # Final linear projection
        return self.out_linear(out)

class FeedForward(nn.Module):
    """Improved feed-forward network"""
    
    def __init__(self, model_dim: int, ff_dim: int = None, dropout: float = 0.1):
        super().__init__()
        if ff_dim is None:
            ff_dim = 4 * model_dim
        
        self.linear1 = nn.Linear(model_dim, ff_dim)
        self.linear2 = nn.Linear(ff_dim, model_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()  # Better than ReLU for transformers
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))

class TransformerBlock(nn.Module):
    """Enhanced transformer block"""
    
    def __init__(self, model_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        
        self.attention = MultiHeadAttention(model_dim, num_heads, dropout)
        self.feed_forward = FeedForward(model_dim, dropout=dropout)
        
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm architecture (better training stability)
        attn_out = self.attention(self.ln1(x))
        x = x + self.dropout(attn_out)
        
        ff_out = self.feed_forward(self.ln2(x))
        x = x + self.dropout(ff_out)
        
        return x

class AdvancedGPTTrainer:
    """Advanced trainer with better optimization and generation"""
    
    def __init__(self, model: ImprovedGPT, tokenizer: AdvancedTokenizer, 
                 learning_rate: float = 3e-4, weight_decay: float = 0.01):
        self.model = model
        self.tokenizer = tokenizer
        
        # Advanced optimizer
        self.optimizer = optim.AdamW(
            model.parameters(), 
            lr=learning_rate, 
            weight_decay=weight_decay,
            betas=(0.9, 0.95)
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=1000, eta_min=learning_rate * 0.1
        )
        
        self.criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.word_to_int[tokenizer.PAD_TOKEN])
        
        # Training metrics
        self.train_losses = []
        self.best_loss = float('inf')
    
    def prepare_batch(self, texts: List[str], context_length: int, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prepare training batch with proper padding"""
        # Encode all texts
        encoded_texts = []
        for text in texts:
            tokens = self.tokenizer.encode(text)
            encoded_texts.extend(tokens)
        
        # Generate random sequences
        if len(encoded_texts) < context_length + 1:
            raise ValueError(f"Not enough tokens. Need at least {context_length + 1}, got {len(encoded_texts)}")
        
        max_start = len(encoded_texts) - context_length - 1
        start_indices = torch.randint(0, max_start, (batch_size,))
        
        X = torch.zeros(batch_size, context_length, dtype=torch.long)
        Y = torch.zeros(batch_size, context_length, dtype=torch.long)
        
        for i, start_idx in enumerate(start_indices):
            seq = encoded_texts[start_idx:start_idx + context_length + 1]
            X[i] = torch.tensor(seq[:-1])
            Y[i] = torch.tensor(seq[1:])
        
        return X, Y
    
    def train_step(self, X: torch.Tensor, Y: torch.Tensor) -> float:
        """Single training step with gradient clipping"""
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        logits = self.model(X)  # (B, T, V)
        
        # Reshape for loss calculation
        B, T, V = logits.shape
        logits = logits.view(B * T, V)
        targets = Y.view(B * T)
        
        # Calculate loss
        loss = self.criterion(logits, targets)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        self.scheduler.step()
        
        return loss.item()
    
    def train(self, texts: List[str], epochs: int = 100, batch_size: int = 8, 
              context_length: int = 128, print_every: int = 10, save_every: int = 50):
        """Train the model with advanced features"""
        
        print(f"Starting training for {epochs} epochs...")
        print(f"Vocabulary size: {self.tokenizer.get_vocab_size()}")
        print(f"Total texts: {len(texts)}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(epochs):
            try:
                X, Y = self.prepare_batch(texts, context_length, batch_size)
                loss = self.train_step(X, Y)
                
                self.train_losses.append(loss)
                
                if epoch % print_every == 0:
                    lr = self.optimizer.param_groups[0]['lr']
                    print(f"Epoch {epoch:4d} | Loss: {loss:.4f} | LR: {lr:.6f}")
                
                # Save best model
                if loss < self.best_loss:
                    self.best_loss = loss
                
                # Save checkpoint
                if epoch % save_every == 0 and epoch > 0:
                    self.save_model(f"checkpoint_epoch_{epoch}.pth")
                    
            except ValueError as e:
                print(f"Training error: {e}")
                break
        
        print("Training completed!")
        print(f"Best loss: {self.best_loss:.4f}")
    
    def generate(self, prompt: str, max_tokens: int = 100, temperature: float = 0.8, 
                 top_k: int = 50, top_p: float = 0.9) -> str:
        """Generate text with advanced sampling techniques"""
        self.model.eval()
        
        # Encode prompt
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(tokens) == 0:
            tokens = [self.tokenizer.word_to_int[self.tokenizer.BOS_TOKEN]]
        
        # Convert to tensor
        context = torch.tensor(tokens).unsqueeze(0)  # (1, T)
        
        with torch.no_grad():
            for _ in range(max_tokens):
                # Crop context if too long
                if context.size(1) > self.model.context_length:
                    context = context[:, -self.model.context_length:]
                
                # Get predictions
                logits = self.model(context)[:, -1, :]  # (1, V)
                
                # Apply temperature
                logits = logits / temperature
                
                # Top-k filtering
                if top_k > 0:
                    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                    logits[indices_to_remove] = float('-inf')
                
                # Top-p (nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    # Remove tokens with cumulative probability above the threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = float('-inf')
                
                # Sample next token
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Check for end token
                if next_token.item() == self.tokenizer.word_to_int[self.tokenizer.EOS_TOKEN]:
                    break
                
                # Add to context
                context = torch.cat([context, next_token], dim=1)
        
        # Decode generated tokens
        generated_tokens = context[0].tolist()
        return self.tokenizer.decode(generated_tokens, skip_special=True)
    
    def save_model(self, filepath: str):
        """Save model and tokenizer"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'tokenizer': self.tokenizer,
            'train_losses': self.train_losses,
            'best_loss': self.best_loss
        }
        torch.save(checkpoint, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model and tokenizer"""
        checkpoint = torch.load(filepath)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.tokenizer = checkpoint['tokenizer']
        self.train_losses = checkpoint.get('train_losses', [])
        self.best_loss = checkpoint.get('best_loss', float('inf'))
        print(f"Model loaded from {filepath}")

def load_quality_training_data() -> List[str]:
    """Load high-quality training texts"""
    
    # Sample high-quality texts for training
    texts = [
        """
        The art of writing is the art of discovering what you believe. Writing is thinking on paper.
        It is a way to explore ideas, to test them, to refine them. When we write, we engage in a 
        conversation with ourselves and with our readers. Good writing requires clarity of thought
        and precision of expression.
        """,
        """
        Artificial intelligence represents one of the most significant technological advances of our time.
        Machine learning algorithms can now process vast amounts of data and identify patterns that
        would be impossible for humans to detect. However, with great power comes great responsibility.
        We must ensure that AI systems are developed ethically and used for the benefit of humanity.
        """,
        """
        The natural world is a complex system of interconnected relationships. Every organism plays
        a role in maintaining the delicate balance of ecosystems. When we protect biodiversity, we
        are protecting the foundation of life itself. Conservation efforts must be based on scientific
        understanding and supported by policy and public awareness.
        """,
        """
        Education is the most powerful tool for changing the world. It empowers individuals to think
        critically, solve problems, and contribute to society. Quality education should be accessible
        to all, regardless of background or circumstances. Teachers play a crucial role in shaping
        the minds of future generations.
        """,
        """
        Technology has transformed the way we communicate, work, and live. Social media platforms
        connect people across the globe, while cloud computing enables collaboration on an unprecedented
        scale. However, we must also consider the implications of our digital footprint and the
        importance of maintaining privacy and security in the digital age.
        """,
        """
        The pursuit of scientific knowledge has led to remarkable discoveries about the universe.
        From the smallest subatomic particles to the largest cosmic structures, science reveals
        the fundamental principles that govern reality. The scientific method provides a reliable
        framework for understanding the world around us.
        """,
        """
        Literature has the power to transport us to different worlds and help us understand the
        human experience. Through stories, poems, and plays, writers explore themes of love, loss,
        identity, and meaning. Reading literature broadens our perspective and develops our empathy
        for others.
        """,
        """
        Economic systems shape the distribution of resources and opportunities in society. Understanding
        economics helps us make informed decisions about personal finances and public policy. The
        principles of supply and demand, market efficiency, and economic growth are fundamental to
        modern economies.
        """,
        """
        The history of human civilization is a story of innovation, conflict, and progress. By studying
        the past, we can better understand the present and make informed decisions about the future.
        Historical events are shaped by complex interactions between individuals, institutions, and
        broader social forces.
        """,
        """
        Music is a universal language that transcends cultural boundaries. It has the power to evoke
        emotions, tell stories, and bring people together. From classical symphonies to contemporary
        pop songs, music reflects the diversity and creativity of human expression.
        """
    ]
    
    # Repeat texts to create more training data
    expanded_texts = []
    for text in texts:
        for _ in range(10):  # Repeat each text 10 times
            expanded_texts.append(text.strip())
    
    return expanded_texts

def train_advanced_gpt():
    """Train the advanced GPT model"""
    
    print("=== Advanced GPT Training ===")
    
    # Load training data
    texts = load_quality_training_data()
    print(f"Loaded {len(texts)} training texts")
    
    # Initialize tokenizer
    tokenizer = AdvancedTokenizer(vocab_size=8000)
    tokenizer.build_vocab(texts)
    
    # Model configuration
    config = {
        'vocab_size': tokenizer.get_vocab_size(),
        'model_dim': 512,
        'num_heads': 8,
        'num_blocks': 8,
        'context_length': 256,
        'dropout': 0.1,
        'learning_rate': 3e-4,
        'weight_decay': 0.01,
        'batch_size': 4,
        'epochs': 300
    }
    
    print(f"\nAdvanced Model Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Initialize model
    model = ImprovedGPT(
        vocab_size=config['vocab_size'],
        model_dim=config['model_dim'],
        num_heads=config['num_heads'],
        num_blocks=config['num_blocks'],
        context_length=config['context_length'],
        dropout=config['dropout']
    )
    
    # Calculate parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")
    
    # Initialize trainer
    trainer = AdvancedGPTTrainer(
        model, tokenizer, 
        learning_rate=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Train the model
    trainer.train(
        texts=texts,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        context_length=config['context_length'],
        print_every=20,
        save_every=100
    )
    
    # Save final model
    trainer.save_model("advanced_gpt_final.pth")
    
    # Test generation
    print("\n" + "="*60)
    print("TESTING ADVANCED TEXT GENERATION")
    print("="*60)
    
    test_prompts = [
        "The art of writing",
        "Artificial intelligence represents",
        "Education is the most powerful",
        "Technology has transformed",
        "The pursuit of scientific knowledge"
    ]
    
    for prompt in test_prompts:
        print(f"\nPrompt: '{prompt}'")
        
        # Generate with different temperatures
        for temp in [0.7, 1.0]:
            generated = trainer.generate(
                prompt=prompt,
                max_tokens=50,
                temperature=temp,
                top_k=50,
                top_p=0.9
            )
            print(f"Temperature {temp}: {generated}")
        print("-" * 40)

if __name__ == "__main__":
    train_advanced_gpt()

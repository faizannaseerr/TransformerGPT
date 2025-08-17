#!/usr/bin/env python3
"""
Custom training script for GPT model with your own data
"""

from gpt import GPT, GPTTrainer, Tokenizer, Solution
import torch

def train_with_custom_data():
    """Train the GPT model with your own text data"""
    
    # Example: Load your text data
    # You can replace this with your own text file
    sample_text = """
    To be or not to be, that is the question. Whether 'tis nobler in the mind to suffer
    the slings and arrows of outrageous fortune, or to take arms against a sea of troubles
    and by opposing end them. To die, to sleep, no more; and by a sleep to say we end
    the heart-ache and the thousand natural shocks that flesh is heir to: 'tis a consummation
    devoutly to be wished. To die, to sleep; to sleep, perchance to dream—ay, there's the rub:
    for in that sleep of death what dreams may come, when we have shuffled off this mortal coil,
    must give us pause. There's the respect that makes calamity of so long life.
    
    The quick brown fox jumps over the lazy dog. The five boxing wizards jump quickly.
    Pack my box with five dozen liquor jugs. How vexingly quick daft zebras jump!
    
    Machine learning is the study of computer algorithms that can improve automatically through experience.
    Deep learning is part of a broader family of machine learning methods based on artificial neural networks.
    Natural language processing combines computational linguistics with statistical machine learning.
    """ * 20  # Repeat for more training data
    
    print("=== GPT Training Script ===")
    print(f"Training text length: {len(sample_text)} characters")
    
    # Initialize tokenizer
    tokenizer = Tokenizer()
    tokenizer.build_vocab(sample_text)
    
    # Model hyperparameters - you can adjust these
    config = {
        'vocab_size': tokenizer.vocab_size,
        'model_dim': 256,      # Increased from 128
        'num_heads': 8,
        'num_blocks': 6,       # Increased from 4
        'context_length': 128, # Increased from 64
        'learning_rate': 3e-4, # Slightly lower learning rate
        'batch_size': 8,       # Smaller batch for better learning
        'epochs': 500          # More epochs
    }
    
    print(f"\nModel Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Initialize model
    model = GPT(
        vocab_size=config['vocab_size'],
        model_dim=config['model_dim'],
        num_heads=config['num_heads'],
        num_blocks=config['num_blocks'],
        context_length=config['context_length']
    )
    
    # Calculate total parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal model parameters: {total_params:,}")
    
    # Initialize trainer
    trainer = GPTTrainer(model, tokenizer, learning_rate=config['learning_rate'])
    
    # Train the model
    print(f"\nStarting training...")
    trainer.train(
        text=sample_text,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        context_length=config['context_length'],
        print_every=50
    )
    
    # Save the model
    trainer.save_model("custom_gpt_model.pth")
    
    # Test generation with different seeds
    print("\n" + "="*60)
    print("TESTING TEXT GENERATION")
    print("="*60)
    
    test_seeds = [
        "To be or not",
        "The quick brown",
        "Machine learning",
        "Deep learning is"
    ]
    
    model.eval()
    solution = Solution()
    
    for seed in test_seeds:
        print(f"\nSeed: '{seed}'")
        try:
            # Prepare seed
            seed_tokens = tokenizer.encode(seed)
            if len(seed_tokens) < config['context_length']:
                # Pad with a special padding token (use 0)
                seed_tokens += [0] * (config['context_length'] - len(seed_tokens))
            else:
                seed_tokens = seed_tokens[:config['context_length']]
            
            context = torch.tensor(seed_tokens).unsqueeze(0)
            
            # Generate text
            generated = solution.generate(
                model=model,
                new_tokens=100,
                context=context,
                context_length=config['context_length'],
                int_to_vocab=tokenizer.int_to_vocab
            )
            
            print(f"Generated: '{generated[:200]}{'...' if len(generated) > 200 else ''}'")
            
        except Exception as e:
            print(f"Error generating from seed '{seed}': {e}")

def load_and_test_model():
    """Load a saved model and test generation"""
    
    # Load the saved model
    try:
        checkpoint = torch.load("custom_gpt_model.pth")
        tokenizer = checkpoint['tokenizer']
        
        # Recreate model with same architecture
        model = GPT(
            vocab_size=tokenizer.vocab_size,
            model_dim=256,
            num_heads=8,
            num_blocks=6,
            context_length=128
        )
        
        # Load the trained weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        print("Model loaded successfully!")
        
        # Interactive generation
        while True:
            seed = input("\nEnter a seed text (or 'quit' to exit): ").strip()
            if seed.lower() == 'quit':
                break
                
            if not seed:
                continue
                
            try:
                seed_tokens = tokenizer.encode(seed)
                if len(seed_tokens) < 128:
                    seed_tokens += [0] * (128 - len(seed_tokens))
                else:
                    seed_tokens = seed_tokens[:128]
                
                context = torch.tensor(seed_tokens).unsqueeze(0)
                solution = Solution()
                
                generated = solution.generate(
                    model=model,
                    new_tokens=150,
                    context=context,
                    context_length=128,
                    int_to_vocab=tokenizer.int_to_vocab
                )
                
                print(f"Generated: {generated}")
                
            except Exception as e:
                print(f"Error: {e}")
                
    except FileNotFoundError:
        print("No saved model found. Run training first!")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        load_and_test_model()
    else:
        train_with_custom_data()

#!/usr/bin/env python3
"""
Interactive GPT text generation script
"""

import torch
from advanced_gpt import ImprovedGPT, AdvancedGPTTrainer, AdvancedTokenizer
import sys
import os

def load_trained_model(model_path: str = "advanced_gpt_final.pth"):
    """Load a trained model for interactive generation"""
    
    if not os.path.exists(model_path):
        print(f"Model file '{model_path}' not found!")
        print("Please train the model first by running: python advanced_gpt.py")
        return None, None
    
    print(f"Loading model from {model_path}...")
    
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        tokenizer = checkpoint['tokenizer']
        
        # Recreate model with saved architecture
        model = ImprovedGPT(
            vocab_size=tokenizer.get_vocab_size(),
            model_dim=512,
            num_heads=8,
            num_blocks=8,
            context_length=256,
            dropout=0.1
        )
        
        # Load trained weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        # Create trainer for generation methods
        trainer = AdvancedGPTTrainer(model, tokenizer)
        
        print("Model loaded successfully!")
        print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        if 'best_loss' in checkpoint:
            print(f"Best training loss: {checkpoint['best_loss']:.4f}")
        
        return trainer, tokenizer
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def interactive_generation():
    """Interactive text generation interface"""
    
    print("="*60)
    print("🤖 ADVANCED GPT INTERACTIVE TEXT GENERATOR")
    print("="*60)
    
    # Load model
    trainer, tokenizer = load_trained_model()
    if trainer is None:
        return
    
    print("\n📝 Instructions:")
    print("- Enter a prompt to generate text")
    print("- Type 'quit' or 'exit' to stop")
    print("- Type 'settings' to adjust generation parameters")
    print("- Type 'examples' to see example prompts")
    print()
    
    # Default generation settings
    settings = {
        'max_tokens': 100,
        'temperature': 0.8,
        'top_k': 50,
        'top_p': 0.9
    }
    
    while True:
        try:
            # Get user input
            prompt = input("🎯 Enter prompt: ").strip()
            
            if prompt.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            elif prompt.lower() == 'settings':
                show_settings_menu(settings)
                continue
            
            elif prompt.lower() == 'examples':
                show_examples()
                continue
            
            elif not prompt:
                print("⚠️  Please enter a prompt or 'quit' to exit")
                continue
            
            # Generate text
            print(f"\n🔮 Generating text (temperature={settings['temperature']})...")
            print("-" * 40)
            
            generated_text = trainer.generate(
                prompt=prompt,
                max_tokens=settings['max_tokens'],
                temperature=settings['temperature'],
                top_k=settings['top_k'],
                top_p=settings['top_p']
            )
            
            print(f"📖 Generated text:\n{generated_text}")
            print("-" * 40)
            
            # Option to generate variations
            while True:
                choice = input("\n🔄 Generate another variation? (y/n/settings): ").strip().lower()
                
                if choice in ['n', 'no']:
                    break
                elif choice == 'settings':
                    show_settings_menu(settings)
                elif choice in ['y', 'yes', '']:
                    # Generate with different temperature for variation
                    var_temp = min(settings['temperature'] + 0.2, 1.5)
                    print(f"\n🔮 Generating variation (temperature={var_temp})...")
                    print("-" * 40)
                    
                    variation = trainer.generate(
                        prompt=prompt,
                        max_tokens=settings['max_tokens'],
                        temperature=var_temp,
                        top_k=settings['top_k'],
                        top_p=settings['top_p']
                    )
                    
                    print(f"📖 Variation:\n{variation}")
                    print("-" * 40)
                    break
                else:
                    print("Please enter 'y' for yes or 'n' for no")
            
            print()
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            continue

def show_settings_menu(settings: dict):
    """Show and modify generation settings"""
    
    print("\n⚙️  Current Settings:")
    print(f"  Max tokens: {settings['max_tokens']}")
    print(f"  Temperature: {settings['temperature']}")
    print(f"  Top-k: {settings['top_k']}")
    print(f"  Top-p: {settings['top_p']}")
    print()
    
    while True:
        choice = input("Change setting (max_tokens/temperature/top_k/top_p/done): ").strip().lower()
        
        if choice == 'done':
            break
        elif choice == 'max_tokens':
            try:
                new_val = int(input(f"Enter max tokens (current: {settings['max_tokens']}): "))
                if 10 <= new_val <= 500:
                    settings['max_tokens'] = new_val
                    print(f"✅ Max tokens set to {new_val}")
                else:
                    print("❌ Please enter a value between 10 and 500")
            except ValueError:
                print("❌ Please enter a valid number")
        
        elif choice == 'temperature':
            try:
                new_val = float(input(f"Enter temperature (current: {settings['temperature']}): "))
                if 0.1 <= new_val <= 2.0:
                    settings['temperature'] = new_val
                    print(f"✅ Temperature set to {new_val}")
                else:
                    print("❌ Please enter a value between 0.1 and 2.0")
            except ValueError:
                print("❌ Please enter a valid number")
        
        elif choice == 'top_k':
            try:
                new_val = int(input(f"Enter top-k (current: {settings['top_k']}): "))
                if 1 <= new_val <= 200:
                    settings['top_k'] = new_val
                    print(f"✅ Top-k set to {new_val}")
                else:
                    print("❌ Please enter a value between 1 and 200")
            except ValueError:
                print("❌ Please enter a valid number")
        
        elif choice == 'top_p':
            try:
                new_val = float(input(f"Enter top-p (current: {settings['top_p']}): "))
                if 0.1 <= new_val <= 1.0:
                    settings['top_p'] = new_val
                    print(f"✅ Top-p set to {new_val}")
                else:
                    print("❌ Please enter a value between 0.1 and 1.0")
            except ValueError:
                print("❌ Please enter a valid number")
        else:
            print("❌ Invalid option")

def show_examples():
    """Show example prompts"""
    
    examples = [
        "The art of writing",
        "Technology has transformed",
        "Education is important because",
        "In the future, we will",
        "The most interesting thing about science",
        "When I think about creativity",
        "The challenge of artificial intelligence",
        "Music has the power to",
        "The natural world teaches us",
        "Communication is essential for"
    ]
    
    print("\n💡 Example prompts to try:")
    for i, example in enumerate(examples, 1):
        print(f"  {i:2d}. {example}")
    print()

def batch_generation():
    """Generate text for multiple prompts at once"""
    
    print("="*60)
    print("📝 BATCH TEXT GENERATION")
    print("="*60)
    
    # Load model
    trainer, tokenizer = load_trained_model()
    if trainer is None:
        return
    
    prompts = [
        "The future of technology",
        "Education and learning",
        "The beauty of nature",
        "Human creativity and art",
        "Science and discovery"
    ]
    
    settings = [
        {'temperature': 0.7, 'description': 'Conservative'},
        {'temperature': 1.0, 'description': 'Balanced'},
        {'temperature': 1.2, 'description': 'Creative'}
    ]
    
    for prompt in prompts:
        print(f"\n📖 Prompt: '{prompt}'")
        print("=" * len(prompt) + "=========")
        
        for setting in settings:
            print(f"\n🎨 {setting['description']} (temp={setting['temperature']}):")
            
            generated = trainer.generate(
                prompt=prompt,
                max_tokens=80,
                temperature=setting['temperature'],
                top_k=50,
                top_p=0.9
            )
            
            print(generated)
        
        print("-" * 60)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "batch":
        batch_generation()
    else:
        interactive_generation()

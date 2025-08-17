#!/usr/bin/env python3
"""
Quick demo of the advanced GPT text generation
"""

import torch
from advanced_gpt import ImprovedGPT, AdvancedGPTTrainer, AdvancedTokenizer
import os

def demo_generation():
    """Demonstrate the improved text generation"""
    
    print("🚀 ADVANCED GPT DEMONSTRATION")
    print("="*50)
    
    model_path = "advanced_gpt_final.pth"
    
    if not os.path.exists(model_path):
        print(f"❌ Model file '{model_path}' not found!")
        print("Please run: python advanced_gpt.py first to train the model")
        return
    
    # Load model
    print("📦 Loading trained model...")
    checkpoint = torch.load(model_path, map_location='cpu')
    tokenizer = checkpoint['tokenizer']
    
    model = ImprovedGPT(
        vocab_size=tokenizer.get_vocab_size(),
        model_dim=512,
        num_heads=8,
        num_blocks=8,
        context_length=256,
        dropout=0.1
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    trainer = AdvancedGPTTrainer(model, tokenizer)
    
    print(f"✅ Model loaded! ({sum(p.numel() for p in model.parameters()):,} parameters)")
    print(f"📚 Vocabulary size: {tokenizer.get_vocab_size()}")
    print(f"🎯 Best training loss: {checkpoint.get('best_loss', 'N/A'):.4f}")
    
    # Demo prompts with different creativity levels
    demo_prompts = [
        "The future of technology will",
        "Education plays a crucial role in",
        "When we look at the stars",
        "The power of human creativity",
        "Science helps us understand"
    ]
    
    temperatures = [
        (0.6, "🎯 Focused"),
        (0.8, "⚖️  Balanced"), 
        (1.1, "🎨 Creative"),
        (1.4, "🌟 Imaginative")
    ]
    
    print(f"\n📝 GENERATION EXAMPLES")
    print("="*50)
    
    for i, prompt in enumerate(demo_prompts, 1):
        print(f"\n{i}. Prompt: '{prompt}'")
        print("-" * (len(prompt) + 12))
        
        for temp, desc in temperatures:
            generated = trainer.generate(
                prompt=prompt,
                max_tokens=60,
                temperature=temp,
                top_k=50,
                top_p=0.9
            )
            
            print(f"\n{desc} (temp={temp}):")
            print(f"   {generated}")
        
        if i < len(demo_prompts):
            print("\n" + "="*50)
    
    print(f"\n🎉 DEMO COMPLETE!")
    print("💡 To run interactively: python interactive_gpt.py")
    print("🔧 To see batch generation: python interactive_gpt.py batch")

if __name__ == "__main__":
    demo_generation()

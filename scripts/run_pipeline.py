# scripts/run_pipeline.py
"""اجرای کل پایپ‌لاین"""

import sys
sys.path.append('.')
from src.data_downloader import DataDownloader
from src.data_splitter import DataSplitter  
from src.trainer import ModelTrainer
from src.evaluator import ModelEvaluator

def main():
    print("🚀 اجرای کل پایپ‌لاین ML")
    print("=" * 50)
    
    try:
        # 1. دانلود دیتا
        print("1️⃣ دانلود و آماده‌سازی دیتا...")
        downloader = DataDownloader()
        data_path = downloader.download_and_prepare()
        
        # 2. اسپلیت دیتا
        print("\n2️⃣ اسپلیت دیتا...")
        splitter = DataSplitter()
        train_path, test_path = splitter.split_and_save()
        
        # 3. آموزش مدل
        print("\n3️⃣ آموزش مدل...")
        trainer = ModelTrainer()
        model_path, encoder_path = trainer.train_and_save()
        
        # 4. ارزیابی مدل
        print("\n4️⃣ ارزیابی مدل...")
        evaluator = ModelEvaluator()
        results = evaluator.generate_report()
        
        # نتیجه نهایی
        if results:
            accuracy = results['metrics']['accuracy']
            print(f"\n🎉 پایپ‌لاین کامل شد!")
            print(f"🎯 دقت نهایی: {accuracy:.1%}")
            print(f"📁 مدل: {model_path}")
        else:
            print("❌ خطا در ارزیابی")
            
    except Exception as e:
        print(f"❌ خطا در پایپ‌لاین: {e}")

if __name__ == "__main__":
    main()
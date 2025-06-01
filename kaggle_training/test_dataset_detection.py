#!/usr/bin/env python3
"""
Quick test script to verify dataset detection and structure
"""

import os

def explore_kaggle_input():
    """Explore the Kaggle input directory structure"""
    base_input_dir = '/kaggle/input'
    
    print("🔍 Exploring Kaggle input directory structure...")
    print(f"📁 Base directory: {base_input_dir}")
    
    if not os.path.exists(base_input_dir):
        print("❌ /kaggle/input does not exist!")
        return
    
    # List all top-level directories
    top_dirs = os.listdir(base_input_dir)
    print(f"\n📂 Top-level directories: {top_dirs}")
    
    # Explore each directory
    for top_dir in top_dirs:
        top_path = os.path.join(base_input_dir, top_dir)
        if os.path.isdir(top_path):
            print(f"\n🔍 Exploring: {top_path}")
            
            try:
                contents = os.listdir(top_path)
                print(f"   📂 Contents: {contents}")
                
                # Look for dataset structure
                for item in contents:
                    item_path = os.path.join(top_path, item)
                    if os.path.isdir(item_path):
                        print(f"   📁 Subdirectory: {item}")
                        
                        # Check if this looks like a dataset
                        if item.lower() in ['kidney-stone-dataset', 'dataset', 'data']:
                            print(f"   🎯 Potential dataset directory: {item}")
                            sub_contents = os.listdir(item_path)
                            print(f"      📂 Contents: {sub_contents}")
                            
                            # Check for train/valid/test
                            dataset_dirs = ['train', 'valid', 'test']
                            found_dirs = [d for d in dataset_dirs if d in sub_contents]
                            if found_dirs:
                                print(f"      ✅ Found dataset directories: {found_dirs}")
                                
                                # Check structure of train directory
                                if 'train' in found_dirs:
                                    train_path = os.path.join(item_path, 'train')
                                    train_contents = os.listdir(train_path)
                                    print(f"      📁 Train contents: {train_contents}")
                                    
                                    if 'images' in train_contents and 'labels' in train_contents:
                                        images_path = os.path.join(train_path, 'images')
                                        labels_path = os.path.join(train_path, 'labels')
                                        
                                        num_images = len([f for f in os.listdir(images_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                                        num_labels = len([f for f in os.listdir(labels_path) if f.endswith('.txt')])
                                        
                                        print(f"      🎯 FOUND COMPLETE DATASET!")
                                        print(f"         📊 Images: {num_images}")
                                        print(f"         📄 Labels: {num_labels}")
                                        print(f"         📍 Full path: {item_path}")
                                        
                                        return item_path
            
            except PermissionError:
                print(f"   ❌ Permission denied")
            except Exception as e:
                print(f"   ❌ Error: {e}")
    
    return None

if __name__ == "__main__":
    # Test dataset detection
    dataset_path = explore_kaggle_input()
    
    if dataset_path:
        print(f"\n🎉 SUCCESS! Dataset found at: {dataset_path}")
        
        # Test the updated train_models.py logic
        print("\n🧪 Testing updated train_models.py logic...")
        
        # Import the updated function
        from train_models import setup_directories, verify_dataset_structure
        
        dirs = setup_directories(is_kaggle=True)
        print(f"\n📊 Setup results:")
        for key, path in dirs.items():
            print(f"   {key}: {path}")
        
        # Verify structure
        verify_dataset_structure(dirs)
        
    else:
        print("\n❌ No complete dataset structure found")
        print("Please check your dataset upload or directory structure") 
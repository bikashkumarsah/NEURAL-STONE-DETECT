import os
import cv2
import numpy as np
import pandas as pd
import shutil
from PIL import Image
import xml.etree.ElementTree as ET
from sklearn.model_selection import train_test_split
import json

class DataPreprocessor:
    def __init__(self, data_path, output_path):
        self.data_path = data_path
        self.output_path = output_path
        self.class_names = ['Kidney_Stone']
        
    def yolo_to_pascal_voc(self, yolo_bbox, img_width, img_height):
        """Convert YOLO format to Pascal VOC format (xmin, ymin, xmax, ymax)"""
        x_center, y_center, width, height = yolo_bbox
        
        x_center *= img_width
        y_center *= img_height
        width *= img_width
        height *= img_height
        
        xmin = int(x_center - width/2)
        ymin = int(y_center - height/2)
        xmax = int(x_center + width/2)
        ymax = int(y_center + height/2)
        
        return [xmin, ymin, xmax, ymax]
    
    def create_annotation_xml(self, image_path, bboxes, save_path):
        """Create Pascal VOC XML annotation file"""
        img = Image.open(image_path)
        width, height = img.size
        
        root = ET.Element("annotation")
        
        folder = ET.SubElement(root, "folder")
        folder.text = "images"
        
        filename = ET.SubElement(root, "filename")
        filename.text = os.path.basename(image_path)
        
        size = ET.SubElement(root, "size")
        w = ET.SubElement(size, "width")
        w.text = str(width)
        h = ET.SubElement(size, "height")
        h.text = str(height)
        d = ET.SubElement(size, "depth")
        d.text = "3"
        
        for bbox in bboxes:
            obj = ET.SubElement(root, "object")
            name = ET.SubElement(obj, "name")
            name.text = "Kidney_Stone"
            
            bndbox = ET.SubElement(obj, "bndbox")
            xmin = ET.SubElement(bndbox, "xmin")
            xmin.text = str(bbox[0])
            ymin = ET.SubElement(bndbox, "ymin")
            ymin.text = str(bbox[1])
            xmax = ET.SubElement(bndbox, "xmax")
            xmax.text = str(bbox[2])
            ymax = ET.SubElement(bndbox, "ymax")
            ymax.text = str(bbox[3])
        
        tree = ET.ElementTree(root)
        tree.write(save_path)
    
    def prepare_rcnn_data(self):
        """Prepare data for R-CNN training (Pascal VOC format)"""
        rcnn_path = os.path.join(self.output_path, 'rcnn_data')
        os.makedirs(rcnn_path, exist_ok=True)
        os.makedirs(os.path.join(rcnn_path, 'images'), exist_ok=True)
        os.makedirs(os.path.join(rcnn_path, 'annotations'), exist_ok=True)
        
        processed_count = 0
        skipped_count = 0
        
        for split in ['train', 'valid', 'test']:
            images_path = os.path.join(self.data_path, split, 'images')
            labels_path = os.path.join(self.data_path, split, 'labels')
            
            if not os.path.exists(images_path):
                print(f"Skipping {split} - no images directory found")
                continue
                
            for img_file in os.listdir(images_path):
                if img_file.endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(images_path, img_file)
                    label_file = img_file.rsplit('.', 1)[0] + '.txt'
                    label_path = os.path.join(labels_path, label_file)
                    
                    # Check if label file exists and has valid annotations
                    if os.path.exists(label_path):
                        # Read and validate annotations
                        valid_annotations = []
                        
                        try:
                            with open(label_path, 'r') as f:
                                for line in f.readlines():
                                    line = line.strip()
                                    if line:  # Skip empty lines
                                        parts = line.split()
                                        if len(parts) == 5:
                                            class_id, x, y, w, h = map(float, parts)
                                            # Validate annotation values (should be between 0 and 1 for YOLO)
                                            if (0 <= x <= 1 and 0 <= y <= 1 and 
                                                0 < w <= 1 and 0 < h <= 1):
                                                valid_annotations.append((class_id, x, y, w, h))
                        except Exception as e:
                            print(f"Error reading {label_path}: {e}")
                            continue
                        
                        # Only process if we have valid annotations
                        if len(valid_annotations) > 0:
                            try:
                                # Copy image
                                new_img_path = os.path.join(rcnn_path, 'images', f"{split}_{img_file}")
                                shutil.copy2(img_path, new_img_path)
                                
                                # Convert annotations
                                img = Image.open(img_path)
                                img_width, img_height = img.size
                                
                                bboxes = []
                                for class_id, x, y, w, h in valid_annotations:
                                    bbox = self.yolo_to_pascal_voc([x, y, w, h], img_width, img_height)
                                    # Validate converted bounding box
                                    if (bbox[0] < bbox[2] and bbox[1] < bbox[3] and 
                                        bbox[0] >= 0 and bbox[1] >= 0 and
                                        bbox[2] <= img_width and bbox[3] <= img_height):
                                        bboxes.append(bbox)
                                
                                # Only create XML if we have valid bboxes
                                if len(bboxes) > 0:
                                    xml_path = os.path.join(rcnn_path, 'annotations', f"{split}_{img_file.rsplit('.', 1)[0]}.xml")
                                    self.create_annotation_xml(new_img_path, bboxes, xml_path)
                                    processed_count += 1
                                else:
                                    # Remove copied image if no valid bboxes
                                    if os.path.exists(new_img_path):
                                        os.remove(new_img_path)
                                    skipped_count += 1
                                    
                            except Exception as e:
                                print(f"Error processing {img_file}: {e}")
                                skipped_count += 1
                        else:
                            skipped_count += 1
                    else:
                        skipped_count += 1
        
        print(f"R-CNN data preparation complete:")
        print(f"  - Processed: {processed_count} images with valid annotations")
        print(f"  - Skipped: {skipped_count} images (no annotations or invalid)")
        
        return processed_count > 0
    
    def prepare_alexnet_data(self):
        """Prepare data for AlexNet classification (crop regions based on bboxes)"""
        alexnet_path = os.path.join(self.output_path, 'alexnet_data')
        os.makedirs(alexnet_path, exist_ok=True)
        
        for split in ['train', 'valid', 'test']:
            split_path = os.path.join(alexnet_path, split)
            os.makedirs(os.path.join(split_path, 'positive'), exist_ok=True)
            os.makedirs(os.path.join(split_path, 'negative'), exist_ok=True)
            
            images_path = os.path.join(self.data_path, split, 'images')
            labels_path = os.path.join(self.data_path, split, 'labels')
            
            if not os.path.exists(images_path):
                continue
            
            for img_file in os.listdir(images_path):
                if img_file.endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(images_path, img_file)
                    label_file = img_file.rsplit('.', 1)[0] + '.txt'
                    label_path = os.path.join(labels_path, label_file)
                    
                    img = cv2.imread(img_path)
                    img_height, img_width = img.shape[:2]
                    
                    if os.path.exists(label_path):
                        # Extract positive samples (kidney stones)
                        with open(label_path, 'r') as f:
                            for idx, line in enumerate(f.readlines()):
                                parts = line.strip().split()
                                if len(parts) == 5:
                                    class_id, x, y, w, h = map(float, parts)
                                    bbox = self.yolo_to_pascal_voc([x, y, w, h], img_width, img_height)
                                    
                                    # Crop the region
                                    cropped = img[max(0, bbox[1]):min(img_height, bbox[3]), 
                                                max(0, bbox[0]):min(img_width, bbox[2])]
                                    
                                    if cropped.size > 0:
                                        crop_name = f"{split}_{img_file.rsplit('.', 1)[0]}_{idx}.jpg"
                                        cv2.imwrite(os.path.join(split_path, 'positive', crop_name), cropped)
                        
                        # Generate negative samples (random crops without kidney stones)
                        for neg_idx in range(2):  # 2 negative samples per image
                            x1 = np.random.randint(0, max(1, img_width - 64))
                            y1 = np.random.randint(0, max(1, img_height - 64))
                            x2 = min(x1 + 64, img_width)
                            y2 = min(y1 + 64, img_height)
                            
                            cropped = img[y1:y2, x1:x2]
                            if cropped.size > 0:
                                neg_name = f"{split}_{img_file.rsplit('.', 1)[0]}_neg_{neg_idx}.jpg"
                                cv2.imwrite(os.path.join(split_path, 'negative', neg_name), cropped)
    
    def create_dataset_info(self):
        """Create dataset information file"""
        info = {
            'dataset_name': 'Kidney Stone Detection',
            'total_images': 1300,
            'classes': ['Kidney_Stone'],
            'splits': {
                'train': '70%',
                'validation': '15%', 
                'test': '15%'
            },
            'format': 'YOLO v8',
            'description': 'Dataset for kidney stone detection with bounding box annotations'
        }
        
        with open(os.path.join(self.output_path, 'dataset_info.json'), 'w') as f:
            json.dump(info, f, indent=2)
    
    def process_all(self):
        """Process all data formats"""
        os.makedirs(self.output_path, exist_ok=True)
        
        print("Creating R-CNN data...")
        self.prepare_rcnn_data()
        
        print("Creating AlexNet data...")
        self.prepare_alexnet_data()
        
        print("Creating dataset info...")
        self.create_dataset_info()
        
        print("Data preprocessing completed!")

if __name__ == "__main__":
    preprocessor = DataPreprocessor(
        data_path=".",
        output_path="processed_data"
    )
    preprocessor.process_all() 
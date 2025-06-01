import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.nn.functional as F
import cv2
import os
import xml.etree.ElementTree as ET
from PIL import Image
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, average_precision_score
import time
from scipy.optimize import linear_sum_assignment
import math

class KidneyStoneDetectionDataset(Dataset):
    def __init__(self, images_dir, annotations_dir, transforms=None):
        self.images_dir = images_dir
        self.annotations_dir = annotations_dir
        self.transforms = transforms
        
        # Only include images that have corresponding annotation files with valid content
        self.valid_samples = []
        
        if os.path.exists(images_dir):
            image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
            
            for img_file in image_files:
                ann_name = img_file.rsplit('.', 1)[0] + '.xml'
                ann_path = os.path.join(annotations_dir, ann_name)
                
                # Check if annotation file exists and has valid content
                if os.path.exists(ann_path):
                    boxes, labels = self.parse_annotation(ann_path)
                    if len(boxes) > 0 and len(labels) > 0:  # Only include if has valid annotations
                        self.valid_samples.append(img_file)
        
        print(f"Found {len(self.valid_samples)} valid samples with annotations")
    
    def __len__(self):
        return len(self.valid_samples)
    
    def __getitem__(self, idx):
        img_name = self.valid_samples[idx]
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        
        # Get original image size
        orig_w, orig_h = image.size
        
        # Get annotation
        ann_name = img_name.rsplit('.', 1)[0] + '.xml'
        ann_path = os.path.join(self.annotations_dir, ann_name)
        
        boxes, labels = self.parse_annotation(ann_path, orig_w, orig_h)
        
        # Apply transforms
        if self.transforms:
            image = self.transforms(image)
        
        # Pad boxes to max_objects (100 for DETR)
        max_objects = 100
        padded_boxes = torch.zeros((max_objects, 4))
        padded_labels = torch.zeros(max_objects, dtype=torch.long)
        
        num_objects = min(len(boxes), max_objects)
        if num_objects > 0:
            padded_boxes[:num_objects] = torch.tensor(boxes[:num_objects], dtype=torch.float32)
            padded_labels[:num_objects] = torch.tensor(labels[:num_objects], dtype=torch.long)
        
        target = {
            'boxes': padded_boxes,
            'labels': padded_labels,
            'num_objects': torch.tensor(num_objects, dtype=torch.long)
        }
        
        return image, target
    
    def parse_annotation(self, ann_path, img_w, img_h):
        if not os.path.exists(ann_path):
            return [], []
        
        try:
            tree = ET.parse(ann_path)
            root = tree.getroot()
            
            boxes = []
            labels = []
            
            for obj in root.findall('object'):
                bndbox = obj.find('bndbox')
                if bndbox is not None:
                    xmin_elem = bndbox.find('xmin')
                    ymin_elem = bndbox.find('ymin')
                    xmax_elem = bndbox.find('xmax')
                    ymax_elem = bndbox.find('ymax')
                    
                    if all(elem is not None for elem in [xmin_elem, ymin_elem, xmax_elem, ymax_elem]):
                        xmin = float(xmin_elem.text)
                        ymin = float(ymin_elem.text)
                        xmax = float(xmax_elem.text)
                        ymax = float(ymax_elem.text)
                        
                        # Validate bounding box
                        if xmin < xmax and ymin < ymax:
                            # Convert to center_x, center_y, width, height format (normalized)
                            center_x = (xmin + xmax) / 2.0 / img_w
                            center_y = (ymin + ymax) / 2.0 / img_h
                            width = (xmax - xmin) / img_w
                            height = (ymax - ymin) / img_h
                            
                            boxes.append([center_x, center_y, width, height])
                            labels.append(1)  # Kidney stone class
            
            return boxes, labels
            
        except Exception as e:
            print(f"Error parsing annotation {ann_path}: {e}")
            return [], []

class PatchEmbedding(nn.Module):
    """Split image into patches and embed them"""
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        self.projection = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        # x shape: (batch_size, channels, height, width)
        x = self.projection(x)  # (batch_size, embed_dim, num_patches_h, num_patches_w)
        x = x.flatten(2)  # (batch_size, embed_dim, num_patches)
        x = x.transpose(1, 2)  # (batch_size, num_patches, embed_dim)
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query, key, value, mask=None):
        batch_size, seq_len, embed_dim = query.shape
        
        # Generate Q, K, V
        q = self.q_proj(query).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).reshape(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).reshape(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scale = self.head_dim ** -0.5
        attention = (q @ k.transpose(-2, -1)) * scale
        
        if mask is not None:
            attention = attention.masked_fill(mask == 0, -1e9)
        
        attention = attention.softmax(dim=-1)
        attention = self.dropout(attention)
        
        # Apply attention to values
        out = (attention @ v).transpose(1, 2).reshape(batch_size, seq_len, embed_dim)
        out = self.out_proj(out)
        return out

class TransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.self_attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        # Self-attention with residual connection
        x = x + self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x))
        # MLP with residual connection
        x = x + self.mlp(self.norm2(x))
        return x

class TransformerDecoderLayer(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.self_attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.cross_attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm3 = nn.LayerNorm(embed_dim)
        
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, tgt, memory):
        # Self-attention on target sequence
        tgt = tgt + self.self_attn(self.norm1(tgt), self.norm1(tgt), self.norm1(tgt))
        # Cross-attention with encoder output
        tgt = tgt + self.cross_attn(self.norm2(tgt), memory, memory)
        # MLP
        tgt = tgt + self.mlp(self.norm3(tgt))
        return tgt

class ViTDETR(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=2,
                 embed_dim=768, num_encoder_layers=6, num_decoder_layers=6, 
                 num_heads=12, num_queries=100, dropout=0.1):
        super().__init__()
        
        # Vision Transformer backbone
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches
        
        # Positional embedding for patches
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)
        
        # Transformer encoder
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(embed_dim, num_heads, 4, dropout)
            for _ in range(num_encoder_layers)
        ])
        
        # Object queries for decoder
        self.num_queries = num_queries
        self.query_embed = nn.Parameter(torch.randn(num_queries, embed_dim))
        
        # Transformer decoder
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(embed_dim, num_heads, 4, dropout)
            for _ in range(num_decoder_layers)
        ])
        
        # Output heads
        self.class_head = nn.Linear(embed_dim, num_classes)  # Background + kidney stone
        self.bbox_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 4)  # x, y, w, h
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x):
        batch_size = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # (batch_size, num_patches, embed_dim)
        
        # Add positional embedding
        x = x + self.pos_embed
        
        # Transformer encoder
        for layer in self.encoder_layers:
            x = layer(x)
        
        # Prepare decoder input (object queries)
        queries = self.query_embed.unsqueeze(0).repeat(batch_size, 1, 1)  # (batch_size, num_queries, embed_dim)
        
        # Transformer decoder
        for layer in self.decoder_layers:
            queries = layer(queries, x)
        
        # Output heads
        class_logits = self.class_head(queries)  # (batch_size, num_queries, num_classes)
        bbox_coords = self.bbox_head(queries).sigmoid()  # (batch_size, num_queries, 4)
        
        return {
            'pred_logits': class_logits,
            'pred_boxes': bbox_coords
        }

class HungarianMatcher:
    """Computes an assignment between the targets and the predictions of the network"""
    
    def __init__(self, cost_class=1, cost_bbox=1, cost_giou=1):
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
    
    def __call__(self, outputs, targets):
        with torch.no_grad():
            batch_size, num_queries = outputs["pred_logits"].shape[:2]
            
            # Flatten to compute the cost matrices in a batch
            out_prob = outputs["pred_logits"].flatten(0, 1).softmax(-1)  # [batch_size * num_queries, num_classes]
            out_bbox = outputs["pred_boxes"].flatten(0, 1)  # [batch_size * num_queries, 4]
            
            # Also flatten the target labels and boxes
            tgt_ids = torch.cat([v["labels"][:v["num_objects"]] for v in targets])
            tgt_bbox = torch.cat([v["boxes"][:v["num_objects"]] for v in targets])
            
            # Compute the classification cost
            cost_class = -out_prob[:, tgt_ids]
            
            # Compute the L1 cost between boxes
            cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
            
            # Compute the GIoU cost between boxes
            cost_giou = -self.generalized_box_iou(out_bbox, tgt_bbox)
            
            # Final cost matrix
            C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
            C = C.view(batch_size, num_queries, -1).cpu()
            
            sizes = [v["num_objects"] for v in targets]
            indices = [linear_sum_assignment(c[i][:, :sizes[i]]) for i, c in enumerate(C.split(sizes, -1))]
            return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]
    
    def generalized_box_iou(self, boxes1, boxes2):
        """Generalized IoU from https://giou.stanford.edu/"""
        # Ensure we have the right format (center_x, center_y, w, h)
        boxes1 = self.box_cxcywh_to_xyxy(boxes1)
        boxes2 = self.box_cxcywh_to_xyxy(boxes2)
        
        return self.box_iou(boxes1, boxes2)[0]
    
    def box_cxcywh_to_xyxy(self, x):
        x_c, y_c, w, h = x.unbind(-1)
        b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
             (x_c + 0.5 * w), (y_c + 0.5 * h)]
        return torch.stack(b, dim=-1)
    
    def box_iou(self, boxes1, boxes2):
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        
        lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
        rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]
        
        wh = (rb - lt).clamp(min=0)  # [N,M,2]
        inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]
        
        union = area1[:, None] + area2 - inter
        
        iou = inter / union
        return iou, union

class SetCriterion(nn.Module):
    """Loss computation for DETR-style object detection"""
    
    def __init__(self, num_classes, matcher, weight_dict, losses):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        empty_weight = torch.ones(self.num_classes)
        empty_weight[0] = 0.1  # Lower weight for background class
        self.register_buffer('empty_weight', empty_weight)
    
    def loss_labels(self, outputs, targets, indices, num_boxes):
        """Classification loss (NLL)"""
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']
        
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], 0, dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o
        
        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        losses = {'loss_ce': loss_ce}
        
        return losses
    
    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes"""
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
        
        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes
        
        return losses
    
    def _get_src_permutation_idx(self, indices):
        # Permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx
    
    def forward(self, outputs, targets):
        """Loss computation"""
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}
        
        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)
        
        # Compute the average number of target boxes across all nodes
        num_boxes = sum(len(t["labels"][:t["num_objects"]]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        num_boxes = torch.clamp(num_boxes, min=1).item()
        
        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))
        
        return losses
    
    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'boxes': self.loss_boxes,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

class ViTDETRTrainer:
    def __init__(self, model, device, train_loader, val_loader, num_epochs=50):
        self.model = model
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_epochs = num_epochs
        
        # Initialize matcher and criterion
        matcher = HungarianMatcher(cost_class=1, cost_bbox=5, cost_giou=2)
        weight_dict = {'loss_ce': 1, 'loss_bbox': 5}
        losses = ['labels', 'boxes']
        self.criterion = SetCriterion(num_classes=2, matcher=matcher, weight_dict=weight_dict, losses=losses)
        self.criterion.to(device)
        
        # Optimizer and scheduler
        self.optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=20, gamma=0.5)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.val_metrics = []
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        for images, targets in self.train_loader:
            images = images.to(self.device)
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss_dict = self.criterion(outputs, targets)
            
            weight_dict = self.criterion.weight_dict
            losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)
            
            losses.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.1)
            self.optimizer.step()
            
            total_loss += losses.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def validate_epoch(self):
        self.model.eval()
        total_loss = 0
        num_batches = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for images, targets in self.val_loader:
                images = images.to(self.device)
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                
                outputs = self.model(images)
                loss_dict = self.criterion(outputs, targets)
                
                weight_dict = self.criterion.weight_dict
                losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)
                
                total_loss += losses.item()
                num_batches += 1
                
                # Store predictions and targets for metrics (simplified)
                pred_logits = outputs['pred_logits']
                pred_boxes = outputs['pred_boxes']
                
                # Convert to detection format for evaluation
                for i in range(len(targets)):
                    scores = pred_logits[i].softmax(-1)[:, 1]  # Kidney stone class
                    boxes = pred_boxes[i]
                    
                    # Filter by confidence threshold
                    keep = scores > 0.5
                    all_predictions.append({
                        'scores': scores[keep].cpu(),
                        'boxes': boxes[keep].cpu(),
                        'labels': torch.ones(keep.sum(), dtype=torch.long)
                    })
                    
                    # Ground truth
                    num_objects = targets[i]['num_objects'].item()
                    all_targets.append({
                        'boxes': targets[i]['boxes'][:num_objects].cpu(),
                        'labels': targets[i]['labels'][:num_objects].cpu()
                    })
        
        # Calculate metrics
        metrics = self.calculate_detection_metrics(all_predictions, all_targets)
        
        return total_loss / num_batches, metrics
    
    def calculate_detection_metrics(self, predictions, targets):
        """Calculate detection metrics (simplified)"""
        total_tp = 0
        total_fp = 0
        total_fn = 0
        
        for pred, target in zip(predictions, targets):
            pred_boxes = pred['boxes'].numpy()
            target_boxes = target['boxes'].numpy()
            
            if len(pred_boxes) == 0:
                total_fn += len(target_boxes)
                continue
            
            if len(target_boxes) == 0:
                total_fp += len(pred_boxes)
                continue
            
            # Simple IoU-based matching
            tp, fp, fn = self.match_detections(pred_boxes, target_boxes)
            total_tp += tp
            total_fp += fp
            total_fn += fn
        
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': total_tp,
            'fp': total_fp,
            'fn': total_fn
        }
    
    def match_detections(self, pred_boxes, target_boxes, iou_threshold=0.5):
        """Match predicted and target boxes based on IoU"""
        if len(pred_boxes) == 0:
            return 0, 0, len(target_boxes)
        if len(target_boxes) == 0:
            return 0, len(pred_boxes), 0
        
        # Convert from center format to corner format for IoU calculation
        pred_corners = self.cxcywh_to_xyxy(pred_boxes)
        target_corners = self.cxcywh_to_xyxy(target_boxes)
        
        # Calculate IoU matrix
        ious = self.box_iou_numpy(pred_corners, target_corners)
        
        # Match predictions to targets
        matched_targets = set()
        tp = 0
        
        for i in range(len(pred_boxes)):
            best_match = np.argmax(ious[i])
            if ious[i, best_match] >= iou_threshold and best_match not in matched_targets:
                tp += 1
                matched_targets.add(best_match)
        
        fp = len(pred_boxes) - tp
        fn = len(target_boxes) - len(matched_targets)
        
        return tp, fp, fn
    
    def cxcywh_to_xyxy(self, boxes):
        """Convert center format to corner format"""
        if len(boxes) == 0:
            return boxes
        x_c, y_c, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        return np.stack([x_c - w/2, y_c - h/2, x_c + w/2, y_c + h/2], axis=1)
    
    def box_iou_numpy(self, boxes1, boxes2):
        """Calculate IoU between two sets of boxes"""
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        
        ious = np.zeros((len(boxes1), len(boxes2)))
        
        for i, box1 in enumerate(boxes1):
            for j, box2 in enumerate(boxes2):
                # Calculate intersection
                inter_x1 = max(box1[0], box2[0])
                inter_y1 = max(box1[1], box2[1])
                inter_x2 = min(box1[2], box2[2])
                inter_y2 = min(box1[3], box2[3])
                
                if inter_x1 < inter_x2 and inter_y1 < inter_y2:
                    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                    union_area = area1[i] + area2[j] - inter_area
                    ious[i, j] = inter_area / union_area if union_area > 0 else 0
        
        return ious
    
    def train(self):
        print("Starting ViT-DETR training...")
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            start_time = time.time()
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_loss, val_metrics = self.validate_epoch()
            
            # Update scheduler
            self.scheduler.step()
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), 'best_vit_detr_model.pth')
            
            # Log progress
            epoch_time = time.time() - start_time
            print(f"Epoch {epoch+1}/{self.num_epochs}")
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            print(f"Val Precision: {val_metrics['precision']:.4f}, Val Recall: {val_metrics['recall']:.4f}, Val F1: {val_metrics['f1']:.4f}")
            print(f"Time: {epoch_time:.2f}s")
            print("-" * 50)
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_metrics.append(val_metrics)
        
        # Save final model and training history
        torch.save(self.model.state_dict(), 'final_vit_detr_model.pth')
        self.save_training_history()
        
        print("Training completed!")
    
    def save_training_history(self):
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': self.val_metrics
        }
        
        with open('vit_detr_training_history.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        # Plot training curves
        self.plot_training_curves()
    
    def plot_training_curves(self):
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss curves
        ax1.plot(self.train_losses, label='Train Loss')
        ax1.plot(self.val_losses, label='Validation Loss')
        ax1.set_title('Training and Validation Loss - ViT-DETR')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        # Precision curve
        precisions = [m['precision'] for m in self.val_metrics]
        ax2.plot(precisions, label='Validation Precision')
        ax2.set_title('Validation Precision - ViT-DETR')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Precision')
        ax2.legend()
        
        # Recall curve
        recalls = [m['recall'] for m in self.val_metrics]
        ax3.plot(recalls, label='Validation Recall')
        ax3.set_title('Validation Recall - ViT-DETR')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Recall')
        ax3.legend()
        
        # F1 curve
        f1_scores = [m['f1'] for m in self.val_metrics]
        ax4.plot(f1_scores, label='Validation F1')
        ax4.set_title('Validation F1 Score - ViT-DETR')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('F1 Score')
        ax4.legend()
        
        plt.tight_layout()
        plt.savefig('vit_detr_training_curves.png')
        plt.show()

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Detect if running in Kaggle environment
    if os.path.exists('/kaggle/working'):
        base_path = '/kaggle/working'
        print("Running in Kaggle environment")
    else:
        base_path = '.'
        print("Running in local environment")
    
    # Data transforms
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Set paths for processed data
    images_path = os.path.join(base_path, 'processed_data', 'rcnn_data', 'images')
    annotations_path = os.path.join(base_path, 'processed_data', 'rcnn_data', 'annotations')
    
    print(f"Images path: {images_path}")
    print(f"Annotations path: {annotations_path}")
    
    # Create datasets
    full_dataset = KidneyStoneDetectionDataset(
        images_path,
        annotations_path,
        transforms=None
    )
    
    if len(full_dataset) == 0:
        print("Error: No training or validation data found!")
        print("Please check the processed data paths.")
        return
    
    print(f"Total valid samples found: {len(full_dataset)}")
    
    # Split dataset into train and validation (80/20)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    train_indices = list(range(train_size))
    val_indices = list(range(train_size, len(full_dataset)))
    
    # Create subset datasets with transforms
    class TransformDataset(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        
        def __getitem__(self, index):
            image, target = self.subset[index]
            if self.transform:
                image = self.transform(image)
            return image, target
        
        def __len__(self):
            return len(self.subset)
    
    train_subset = torch.utils.data.Subset(full_dataset, train_indices)
    val_subset = torch.utils.data.Subset(full_dataset, val_indices)
    
    train_dataset = TransformDataset(train_subset, train_transforms)
    val_dataset = TransformDataset(val_subset, val_transforms)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create data loaders
    def collate_fn(batch):
        batch = [item for item in batch if item is not None]
        if len(batch) == 0:
            return [], []
        return tuple(zip(*batch))
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,  # Smaller batch size for transformer models
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    # Create ViT-DETR model
    model = ViTDETR(
        img_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=2,  # Background + kidney stone
        embed_dim=768,
        num_encoder_layers=6,
        num_decoder_layers=6,
        num_heads=12,
        num_queries=100
    ).to(device)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"ViT-DETR Model:")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create trainer and train
    trainer = ViTDETRTrainer(model, device, train_loader, val_loader, num_epochs=50)
    trainer.train()

if __name__ == "__main__":
    main() 
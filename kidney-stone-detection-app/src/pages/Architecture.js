import React from 'react';
import {
    Container,
    Typography,
    Paper,
    Grid,
    Card,
    CardContent,
    List,
    ListItem,
    ListItemText,
    Box,
    Divider,
} from '@mui/material';

const Architecture = () => {
    return (
        <Container maxWidth="lg" sx={{ py: 4 }}>
            <div>
                <Typography variant="h3" component="h1" gutterBottom align="center">
                    Model Architecture
                </Typography>
                <Typography variant="h6" color="text.secondary" align="center" sx={{ mb: 4 }}>
                    Technical details and architecture specifications of our AI models
                </Typography>

                <Grid container spacing={4}>
                    {/* Faster R-CNN Architecture */}
                    <Grid item xs={12}>
                        <Paper elevation={3} sx={{ p: 3 }}>
                            <Typography variant="h4" gutterBottom color="primary">
                                Faster R-CNN Architecture
                            </Typography>
                            <Grid container spacing={3}>
                                <Grid item xs={12} md={6}>
                                    <Typography variant="h6" gutterBottom>
                                        Architecture Overview
                                    </Typography>
                                    <List>
                                        <ListItem>
                                            <ListItemText
                                                primary="Backbone: ResNet-50"
                                                secondary="Pre-trained on ImageNet for feature extraction"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Feature Pyramid Network (FPN)"
                                                secondary="Multi-scale feature representation"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Region Proposal Network (RPN)"
                                                secondary="Generates object proposals"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="ROI Head"
                                                secondary="Classification and bounding box regression"
                                            />
                                        </ListItem>
                                    </List>
                                </Grid>
                                <Grid item xs={12} md={6}>
                                    <Typography variant="h6" gutterBottom>
                                        Training Configuration
                                    </Typography>
                                    <List>
                                        <ListItem>
                                            <ListItemText
                                                primary="Optimizer: AdamW"
                                                secondary="Learning rate: 0.0001"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Batch Size: 16"
                                                secondary="Optimized for GPU memory"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Epochs: 50"
                                                secondary="With early stopping"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Input Size: Variable"
                                                secondary="Min 800px, Max 1333px"
                                            />
                                        </ListItem>
                                    </List>
                                </Grid>
                            </Grid>
                        </Paper>
                    </Grid>

                    {/* AlexNet Architecture */}
                    <Grid item xs={12}>
                        <Paper elevation={3} sx={{ p: 3 }}>
                            <Typography variant="h4" gutterBottom color="secondary">
                                AlexNet Architecture
                            </Typography>
                            <Grid container spacing={3}>
                                <Grid item xs={12} md={6}>
                                    <Typography variant="h6" gutterBottom>
                                        Layer Structure
                                    </Typography>
                                    <List>
                                        <ListItem>
                                            <ListItemText
                                                primary="Conv1: 64 filters (11×11)"
                                                secondary="ReLU + MaxPool (3×3)"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Conv2: 192 filters (5×5)"
                                                secondary="ReLU + MaxPool (3×3)"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Conv3: 384 filters (3×3)"
                                                secondary="ReLU activation"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Conv4: 256 filters (3×3)"
                                                secondary="ReLU activation"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Conv5: 256 filters (3×3)"
                                                secondary="ReLU + MaxPool (3×3)"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="FC Layers: 4096 → 4096 → 2"
                                                secondary="Dropout (0.5) + Binary output"
                                            />
                                        </ListItem>
                                    </List>
                                </Grid>
                                <Grid item xs={12} md={6}>
                                    <Typography variant="h6" gutterBottom>
                                        Training Configuration
                                    </Typography>
                                    <List>
                                        <ListItem>
                                            <ListItemText
                                                primary="Optimizer: Adam"
                                                secondary="Learning rate: 0.001"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Batch Size: 64"
                                                secondary="Efficient batch processing"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Epochs: 100"
                                                secondary="Extended training for convergence"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Input Size: 224×224"
                                                secondary="Fixed resolution with normalization"
                                            />
                                        </ListItem>
                                    </List>
                                </Grid>
                            </Grid>
                        </Paper>
                    </Grid>

                    {/* ViT-DETR Architecture */}
                    <Grid item xs={12}>
                        <Paper elevation={3} sx={{ p: 3 }}>
                            <Typography variant="h4" gutterBottom color="success.main">
                                ViT-DETR Architecture
                            </Typography>
                            <Grid container spacing={3}>
                                <Grid item xs={12} md={6}>
                                    <Typography variant="h6" gutterBottom>
                                        Vision Transformer Components
                                    </Typography>
                                    <List>
                                        <ListItem>
                                            <ListItemText
                                                primary="Patch Embedding: 16×16 patches"
                                                secondary="224×224 → 196 patches"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Transformer Encoder: 6 layers"
                                                secondary="12 attention heads, 768 embed dim"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Object Queries: 100"
                                                secondary="Learnable detection queries"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Transformer Decoder: 6 layers"
                                                secondary="Cross-attention with encoder"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Dual Heads"
                                                secondary="Classification + BBox regression"
                                            />
                                        </ListItem>
                                    </List>
                                </Grid>
                                <Grid item xs={12} md={6}>
                                    <Typography variant="h6" gutterBottom>
                                        Training Configuration
                                    </Typography>
                                    <List>
                                        <ListItem>
                                            <ListItemText
                                                primary="Optimizer: AdamW"
                                                secondary="Learning rate: 1e-4, Weight decay: 1e-4"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Batch Size: 4"
                                                secondary="Memory-optimized for transformers"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Epochs: 50"
                                                secondary="Hungarian matching loss"
                                            />
                                        </ListItem>
                                        <ListItem>
                                            <ListItemText
                                                primary="Input Size: 224×224"
                                                secondary="Normalized to [-1, 1] range"
                                            />
                                        </ListItem>
                                    </List>
                                </Grid>
                            </Grid>
                        </Paper>
                    </Grid>

                    {/* Technical Specifications */}
                    <Grid item xs={12}>
                        <Paper elevation={3} sx={{ p: 3 }}>
                            <Typography variant="h5" gutterBottom>
                                Technical Specifications
                            </Typography>
                            <Box sx={{ mt: 2 }}>
                                <Typography variant="body1" paragraph>
                                    <strong>Hardware Requirements:</strong> CUDA-compatible GPU with 8GB+ VRAM recommended
                                </Typography>
                                <Typography variant="body1" paragraph>
                                    <strong>Framework:</strong> PyTorch 1.9+ with torchvision
                                </Typography>
                                <Typography variant="body1" paragraph>
                                    <strong>Data Format:</strong> YOLO annotations converted to Pascal VOC for R-CNN, patches for AlexNet
                                </Typography>
                                <Typography variant="body1" paragraph>
                                    <strong>Preprocessing:</strong> Normalization, augmentation (rotation, flip, color jitter)
                                </Typography>
                            </Box>
                        </Paper>
                    </Grid>
                </Grid>
            </div>
        </Container>
    );
};

export default Architecture; 
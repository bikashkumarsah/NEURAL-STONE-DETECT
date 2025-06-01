import React from 'react';
import {
    Container,
    Typography,
    Paper,
    Grid,
    Card,
    CardContent,
    Box,
    Chip,
    Avatar,
    List,
    ListItem,
    ListItemIcon,
    ListItemText,
} from '@mui/material';
import {
    Psychology,
    Biotech,
    Speed,
    Security,
    GitHub,
    Email,
    School
} from '@mui/icons-material';

const About = () => {
    const features = [
        {
            icon: <Psychology />,
            title: 'AI-Powered Detection',
            description: 'Advanced machine learning models for accurate kidney stone detection'
        },
        {
            icon: <Biotech />,
            title: 'Medical Grade',
            description: 'Built for medical imaging applications with high precision requirements'
        },
        {
            icon: <Speed />,
            title: 'Fast Processing',
            description: 'Real-time analysis with optimized inference pipelines'
        },
        {
            icon: <Security />,
            title: 'Secure & Private',
            description: 'HIPAA-compliant design with data privacy at the core'
        }
    ];

    const technologies = [
        'PyTorch', 'React', 'Material-UI', 'Flask', 'OpenCV',
        'NumPy', 'Pandas', 'Matplotlib', 'Docker', 'Kubernetes'
    ];

    return (
        <Container maxWidth="lg" sx={{ py: 4 }}>
            <div>
                <Typography variant="h3" component="h1" gutterBottom align="center">
                    About Our Project
                </Typography>
                <Typography variant="h6" color="text.secondary" align="center" sx={{ mb: 4 }}>
                    Advanced AI system for kidney stone detection in medical imaging
                </Typography>

                <Grid container spacing={4}>
                    {/* Project Overview */}
                    <Grid item xs={12}>
                        <Paper elevation={3} sx={{ p: 3 }}>
                            <Typography variant="h4" gutterBottom>
                                Project Overview
                            </Typography>
                            <Typography variant="body1" paragraph>
                                This kidney stone detection system represents a comprehensive approach to medical image analysis
                                using state-of-the-art artificial intelligence. Our system combines three different AI architectures
                                to provide accurate, fast, and reliable detection of kidney stones in medical images.
                            </Typography>
                            <Typography variant="body1" paragraph>
                                The project includes a complete machine learning pipeline from data preprocessing to model deployment,
                                featuring a modern React web application for easy interaction with the AI models. Healthcare
                                professionals can upload medical images and receive instant analysis results with confidence scores
                                and precise localization information.
                            </Typography>
                            <Typography variant="body1" paragraph>
                                Built with scalability and production deployment in mind, the system is containerized and ready
                                for cloud deployment, supporting both individual analysis and batch processing workflows.
                            </Typography>
                        </Paper>
                    </Grid>

                    {/* Key Features */}
                    <Grid item xs={12}>
                        <Typography variant="h4" gutterBottom>
                            Key Features
                        </Typography>
                        <Grid container spacing={3}>
                            {features.map((feature, index) => (
                                <Grid item xs={12} sm={6} md={3} key={index}>
                                    <Card elevation={2} sx={{ height: '100%', textAlign: 'center' }}>
                                        <CardContent>
                                            <Avatar
                                                sx={{
                                                    bgcolor: 'primary.main',
                                                    width: 60,
                                                    height: 60,
                                                    mx: 'auto',
                                                    mb: 2
                                                }}
                                            >
                                                {feature.icon}
                                            </Avatar>
                                            <Typography variant="h6" gutterBottom>
                                                {feature.title}
                                            </Typography>
                                            <Typography variant="body2" color="text.secondary">
                                                {feature.description}
                                            </Typography>
                                        </CardContent>
                                    </Card>
                                </Grid>
                            ))}
                        </Grid>
                    </Grid>

                    {/* Technologies Used */}
                    <Grid item xs={12} md={6}>
                        <Paper elevation={3} sx={{ p: 3, height: '100%' }}>
                            <Typography variant="h5" gutterBottom>
                                Technologies Used
                            </Typography>
                            <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1, mt: 2 }}>
                                {technologies.map((tech, index) => (
                                    <Chip
                                        key={index}
                                        label={tech}
                                        variant="outlined"
                                        color="primary"
                                    />
                                ))}
                            </Box>
                        </Paper>
                    </Grid>

                    {/* Dataset Information */}
                    <Grid item xs={12} md={6}>
                        <Paper elevation={3} sx={{ p: 3, height: '100%' }}>
                            <Typography variant="h5" gutterBottom>
                                Dataset Information
                            </Typography>
                            <List>
                                <ListItem>
                                    <ListItemText
                                        primary="Total Images: 1,300"
                                        secondary="High-quality medical images"
                                    />
                                </ListItem>
                                <ListItem>
                                    <ListItemText
                                        primary="Format: YOLO v8"
                                        secondary="Professional annotation format"
                                    />
                                </ListItem>
                                <ListItem>
                                    <ListItemText
                                        primary="Split: 70/15/15"
                                        secondary="Train/Validation/Test distribution"
                                    />
                                </ListItem>
                                <ListItem>
                                    <ListItemText
                                        primary="Classes: Binary"
                                        secondary="Kidney Stone / No Kidney Stone"
                                    />
                                </ListItem>
                            </List>
                        </Paper>
                    </Grid>

                    {/* Research & Development */}
                    <Grid item xs={12}>
                        <Paper elevation={3} sx={{ p: 3 }}>
                            <Typography variant="h5" gutterBottom>
                                Research & Development
                            </Typography>
                            <Typography variant="body1" paragraph>
                                This project represents cutting-edge research in medical AI, implementing and comparing
                                three distinct approaches to medical image analysis:
                            </Typography>
                            <Grid container spacing={2}>
                                <Grid item xs={12} md={4}>
                                    <Typography variant="h6" color="primary" gutterBottom>
                                        Traditional CNN (AlexNet)
                                    </Typography>
                                    <Typography variant="body2">
                                        Classic deep learning approach with proven reliability and fast inference for
                                        binary classification tasks.
                                    </Typography>
                                </Grid>
                                <Grid item xs={12} md={4}>
                                    <Typography variant="h6" color="primary" gutterBottom>
                                        Object Detection (R-CNN)
                                    </Typography>
                                    <Typography variant="body2">
                                        Advanced two-stage detection providing precise localization with bounding boxes
                                        for detailed analysis.
                                    </Typography>
                                </Grid>
                                <Grid item xs={12} md={4}>
                                    <Typography variant="h6" color="primary" gutterBottom>
                                        Transformer (ViT-DETR)
                                    </Typography>
                                    <Typography variant="body2">
                                        State-of-the-art Vision Transformer with DETR framework for end-to-end
                                        object detection with attention mechanisms.
                                    </Typography>
                                </Grid>
                            </Grid>
                        </Paper>
                    </Grid>

                    {/* Contact & Contributions */}
                    <Grid item xs={12}>
                        <Paper elevation={3} sx={{ p: 3 }}>
                            <Typography variant="h5" gutterBottom>
                                Contact & Contributions
                            </Typography>
                            <Typography variant="body1" paragraph>
                                This project is open-source and welcomes contributions from the medical AI community.
                                We encourage researchers, developers, and healthcare professionals to contribute to the
                                advancement of AI-powered medical imaging.
                            </Typography>
                            <Box sx={{ display: 'flex', gap: 2, flexWrap: 'wrap' }}>
                                <Chip
                                    icon={<GitHub />}
                                    label="View on GitHub"
                                    clickable
                                    color="primary"
                                    variant="outlined"
                                />
                                <Chip
                                    icon={<Email />}
                                    label="Contact Team"
                                    clickable
                                    color="secondary"
                                    variant="outlined"
                                />
                                <Chip
                                    icon={<School />}
                                    label="Research Paper"
                                    clickable
                                    color="success"
                                    variant="outlined"
                                />
                            </Box>
                        </Paper>
                    </Grid>

                    {/* Disclaimer */}
                    <Grid item xs={12}>
                        <Paper elevation={2} sx={{ p: 3, bgcolor: 'warning.light', color: 'warning.contrastText' }}>
                            <Typography variant="h6" gutterBottom>
                                Medical Disclaimer
                            </Typography>
                            <Typography variant="body2">
                                <strong>Important:</strong> This system is designed for research and educational purposes.
                                It should not be used as the sole basis for medical diagnosis or treatment decisions.
                                Always consult with qualified healthcare professionals for medical advice and diagnosis.
                                The AI models provided are demonstrations and require clinical validation before any
                                medical application.
                            </Typography>
                        </Paper>
                    </Grid>
                </Grid>
            </div>
        </Container>
    );
};

export default About; 
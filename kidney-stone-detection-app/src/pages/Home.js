import React from 'react';
import {
    Container,
    Typography,
    Button,
    Grid,
    Card,
    CardContent,
    Box,
    Paper,
    useTheme,
    CardMedia,
} from '@mui/material';
import {
    Biotech,
    Speed,
    CheckCircle,
    Compare,
    Visibility,
    Analytics,
} from '@mui/icons-material';
import { Link } from 'react-router-dom';

const Home = () => {
    const theme = useTheme();

    const features = [
        {
            icon: <Biotech sx={{ fontSize: 40 }} />,
            title: 'AI-Powered Detection',
            description: 'Advanced deep learning models including R-CNN and AlexNet for accurate kidney stone detection.',
        },
        {
            icon: <Speed sx={{ fontSize: 40 }} />,
            title: 'Real-time Analysis',
            description: 'Fast processing and immediate results for medical imaging analysis.',
        },
        {
            icon: <CheckCircle sx={{ fontSize: 40 }} />,
            title: 'High Accuracy',
            description: 'State-of-the-art models trained on 1,300+ annotated medical images.',
        },
        {
            icon: <Compare sx={{ fontSize: 40 }} />,
            title: 'Model Comparison',
            description: 'Compare performance between different architectures and approaches.',
        },
        {
            icon: <Visibility sx={{ fontSize: 40 }} />,
            title: 'Visual Results',
            description: 'Clear visualization of detection results with bounding boxes and confidence scores.',
        },
        {
            icon: <Analytics sx={{ fontSize: 40 }} />,
            title: 'Performance Analytics',
            description: 'Detailed metrics including precision, recall, F1-score, and training curves.',
        },
    ];

    return (
        <Box sx={{ flexGrow: 1 }}>
            {/* Hero Section */}
            <Box
                sx={{
                    background: `linear-gradient(135deg, ${theme.palette.primary.main}15, ${theme.palette.secondary.main}15)`,
                    py: 8,
                    mb: 6,
                }}
            >
                <Container maxWidth="lg">
                    <div>
                        <Grid container spacing={4} alignItems="center">
                            <Grid item xs={12} md={6}>
                                <Typography
                                    variant="h1"
                                    sx={{
                                        mb: 2,
                                        background: `linear-gradient(45deg, ${theme.palette.primary.main}, ${theme.palette.secondary.main})`,
                                        WebkitBackgroundClip: 'text',
                                        WebkitTextFillColor: 'transparent',
                                        backgroundClip: 'text',
                                    }}
                                >
                                    Kidney Stone Detection with AI
                                </Typography>
                                <Typography
                                    variant="h5"
                                    color="text.secondary"
                                    sx={{ mb: 4, lineHeight: 1.6 }}
                                >
                                    Advanced computer vision models for accurate medical image analysis.
                                    Compare R-CNN and AlexNet architectures trained on 1,300+ annotated images.
                                </Typography>
                                <Box sx={{ display: 'flex', gap: 2, flexWrap: 'wrap' }}>
                                    <Button
                                        variant="contained"
                                        size="large"
                                        component={Link}
                                        to="/detection"
                                        sx={{
                                            px: 4,
                                            py: 1.5,
                                            borderRadius: 3,
                                            background: `linear-gradient(45deg, ${theme.palette.primary.main}, ${theme.palette.primary.dark})`,
                                            '&:hover': {
                                                background: `linear-gradient(45deg, ${theme.palette.primary.dark}, ${theme.palette.primary.main})`,
                                            },
                                        }}
                                    >
                                        Try Detection
                                    </Button>
                                    <Button
                                        variant="outlined"
                                        size="large"
                                        component={Link}
                                        to="/comparison"
                                        sx={{
                                            px: 4,
                                            py: 1.5,
                                            borderRadius: 3,
                                            borderColor: theme.palette.primary.main,
                                            color: theme.palette.primary.main,
                                            '&:hover': {
                                                borderColor: theme.palette.primary.dark,
                                                backgroundColor: theme.palette.primary.light,
                                            },
                                        }}
                                    >
                                        Compare Models
                                    </Button>
                                </Box>
                            </Grid>
                            <Grid item xs={12} md={6}>
                                <div>
                                    <Paper
                                        elevation={8}
                                        sx={{
                                            p: 3,
                                            borderRadius: 4,
                                            background: `linear-gradient(135deg, ${theme.palette.background.paper}, ${theme.palette.primary.light}20)`,
                                        }}
                                    >
                                        <Typography variant="h6" color="primary" gutterBottom>
                                            Dataset Overview
                                        </Typography>
                                        <Grid container spacing={2}>
                                            <Grid item xs={6}>
                                                <Typography variant="h4" color="primary" fontWeight="bold">
                                                    1,300
                                                </Typography>
                                                <Typography variant="body2" color="text.secondary">
                                                    Total Images
                                                </Typography>
                                            </Grid>
                                            <Grid item xs={6}>
                                                <Typography variant="h4" color="secondary" fontWeight="bold">
                                                    2
                                                </Typography>
                                                <Typography variant="body2" color="text.secondary">
                                                    AI Models
                                                </Typography>
                                            </Grid>
                                            <Grid item xs={6}>
                                                <Typography variant="h4" color="success.main" fontWeight="bold">
                                                    YOLO
                                                </Typography>
                                                <Typography variant="body2" color="text.secondary">
                                                    Annotation Format
                                                </Typography>
                                            </Grid>
                                            <Grid item xs={6}>
                                                <Typography variant="h4" color="warning.main" fontWeight="bold">
                                                    70/15/15
                                                </Typography>
                                                <Typography variant="body2" color="text.secondary">
                                                    Train/Val/Test Split
                                                </Typography>
                                            </Grid>
                                        </Grid>
                                    </Paper>
                                </div>
                            </Grid>
                        </Grid>
                    </div>
                </Container>
            </Box>

            {/* Features Section */}
            <Container maxWidth="lg" sx={{ mb: 6 }}>
                <div>
                    <Typography
                        variant="h2"
                        align="center"
                        sx={{ mb: 2, color: theme.palette.text.primary }}
                    >
                        Features & Capabilities
                    </Typography>
                    <Typography
                        variant="h6"
                        align="center"
                        color="text.secondary"
                        sx={{ mb: 6 }}
                    >
                        Explore the advanced features of our kidney stone detection system
                    </Typography>

                    <Grid container spacing={3}>
                        {features.map((feature, index) => (
                            <Grid item xs={12} sm={6} md={4} key={index}>
                                <div>
                                    <Card
                                        sx={{
                                            height: '100%',
                                            transition: 'all 0.3s ease',
                                            '&:hover': {
                                                transform: 'translateY(-8px)',
                                                boxShadow: theme.shadows[8],
                                            },
                                            borderRadius: 3,
                                            background: `linear-gradient(135deg, ${theme.palette.background.paper}, ${theme.palette.primary.light}10)`,
                                        }}
                                    >
                                        <CardContent sx={{ p: 3, textAlign: 'center' }}>
                                            <Box
                                                sx={{
                                                    color: theme.palette.primary.main,
                                                    mb: 2,
                                                    display: 'flex',
                                                    justifyContent: 'center',
                                                }}
                                            >
                                                {feature.icon}
                                            </Box>
                                            <Typography variant="h6" gutterBottom fontWeight="600">
                                                {feature.title}
                                            </Typography>
                                            <Typography variant="body2" color="text.secondary" lineHeight={1.6}>
                                                {feature.description}
                                            </Typography>
                                        </CardContent>
                                    </Card>
                                </div>
                            </Grid>
                        ))}
                    </Grid>
                </div>
            </Container>

            {/* CTA Section */}
            <Box
                sx={{
                    background: `linear-gradient(135deg, ${theme.palette.primary.main}, ${theme.palette.secondary.main})`,
                    py: 6,
                    mt: 6,
                }}
            >
                <Container maxWidth="md">
                    <div>
                        <Typography
                            variant="h3"
                            align="center"
                            sx={{ color: 'white', mb: 2, fontWeight: 600 }}
                        >
                            Ready to Get Started?
                        </Typography>
                        <Typography
                            variant="h6"
                            align="center"
                            sx={{ color: 'white', opacity: 0.9, mb: 4 }}
                        >
                            Upload your medical images and experience the power of AI-driven detection
                        </Typography>
                        <Box sx={{ display: 'flex', justifyContent: 'center', gap: 2 }}>
                            <Button
                                variant="contained"
                                size="large"
                                component={Link}
                                to="/detection"
                                sx={{
                                    px: 4,
                                    py: 1.5,
                                    borderRadius: 3,
                                    backgroundColor: 'white',
                                    color: theme.palette.primary.main,
                                    '&:hover': {
                                        backgroundColor: theme.palette.grey[100],
                                    },
                                }}
                            >
                                Start Detection
                            </Button>
                            <Button
                                variant="outlined"
                                size="large"
                                component={Link}
                                to="/architecture"
                                sx={{
                                    px: 4,
                                    py: 1.5,
                                    borderRadius: 3,
                                    borderColor: 'white',
                                    color: 'white',
                                    '&:hover': {
                                        borderColor: 'white',
                                        backgroundColor: 'rgba(255, 255, 255, 0.1)',
                                    },
                                }}
                            >
                                Learn More
                            </Button>
                        </Box>
                    </div>
                </Container>
            </Box>
        </Box>
    );
};

export default Home; 
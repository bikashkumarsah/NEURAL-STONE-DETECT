import React, { useState } from 'react';
import {
    AppBar,
    Toolbar,
    Typography,
    Button,
    IconButton,
    Drawer,
    List,
    ListItem,
    ListItemIcon,
    ListItemText,
    useMediaQuery,
    useTheme,
    Box,
} from '@mui/material';
import {
    Menu as MenuIcon,
    Home as HomeIcon,
    Visibility as VisibilityIcon,
    Compare as CompareIcon,
    Architecture as ArchitectureIcon,
    Analytics as AnalyticsIcon,
    Info as InfoIcon,
    Biotech,
} from '@mui/icons-material';
import { Link, useLocation } from 'react-router-dom';

const Navbar = () => {
    const [mobileOpen, setMobileOpen] = useState(false);
    const theme = useTheme();
    const isMobile = useMediaQuery(theme.breakpoints.down('md'));
    const location = useLocation();

    const menuItems = [
        { text: 'Home', path: '/', icon: <HomeIcon /> },
        { text: 'Detection', path: '/detection', icon: <VisibilityIcon /> },
        { text: 'Comparison', path: '/comparison', icon: <CompareIcon /> },
        { text: 'Architecture', path: '/architecture', icon: <ArchitectureIcon /> },
        { text: 'Performance', path: '/performance', icon: <AnalyticsIcon /> },
        { text: 'About', path: '/about', icon: <InfoIcon /> },
    ];

    const handleDrawerToggle = () => {
        setMobileOpen(!mobileOpen);
    };

    const drawer = (
        <Box sx={{ width: 250, pt: 2 }}>
            <Typography
                variant="h6"
                sx={{
                    px: 2,
                    pb: 2,
                    color: theme.palette.primary.main,
                    fontWeight: 700,
                    display: 'flex',
                    alignItems: 'center',
                    gap: 1,
                }}
            >
                <Biotech />
                Kidney Stone AI
            </Typography>
            <List>
                {menuItems.map((item) => (
                    <ListItem
                        button
                        key={item.text}
                        component={Link}
                        to={item.path}
                        onClick={() => setMobileOpen(false)}
                        sx={{
                            mx: 1,
                            mb: 0.5,
                            borderRadius: 2,
                            backgroundColor:
                                location.pathname === item.path
                                    ? theme.palette.primary.light
                                    : 'transparent',
                            '&:hover': {
                                backgroundColor: theme.palette.primary.light,
                            },
                            transition: 'all 0.3s ease',
                        }}
                    >
                        <ListItemIcon
                            sx={{
                                color:
                                    location.pathname === item.path
                                        ? theme.palette.primary.dark
                                        : theme.palette.text.secondary,
                                minWidth: 40,
                            }}
                        >
                            {item.icon}
                        </ListItemIcon>
                        <ListItemText
                            primary={item.text}
                            sx={{
                                color:
                                    location.pathname === item.path
                                        ? theme.palette.primary.dark
                                        : theme.palette.text.primary,
                            }}
                        />
                    </ListItem>
                ))}
            </List>
        </Box>
    );

    return (
        <>
            <AppBar
                position="sticky"
                elevation={2}
                sx={{
                    backgroundColor: theme.palette.background.paper,
                    borderBottom: `1px solid ${theme.palette.divider}`,
                }}
            >
                <Toolbar sx={{ justifyContent: 'space-between' }}>
                    <Box
                        component={Link}
                        to="/"
                        sx={{
                            display: 'flex',
                            alignItems: 'center',
                            textDecoration: 'none',
                            color: theme.palette.primary.main,
                        }}
                    >
                        <Biotech sx={{ mr: 1, fontSize: 32 }} />
                        <Typography
                            variant="h5"
                            sx={{
                                fontWeight: 700,
                                background: `linear-gradient(45deg, ${theme.palette.primary.main}, ${theme.palette.secondary.main})`,
                                WebkitBackgroundClip: 'text',
                                WebkitTextFillColor: 'transparent',
                                backgroundClip: 'text',
                            }}
                        >
                            Kidney Stone AI
                        </Typography>
                    </Box>

                    {isMobile ? (
                        <IconButton
                            color="primary"
                            aria-label="open drawer"
                            edge="start"
                            onClick={handleDrawerToggle}
                        >
                            <MenuIcon />
                        </IconButton>
                    ) : (
                        <Box sx={{ display: 'flex', gap: 1 }}>
                            {menuItems.map((item) => (
                                <Button
                                    key={item.text}
                                    component={Link}
                                    to={item.path}
                                    startIcon={item.icon}
                                    variant={location.pathname === item.path ? 'contained' : 'text'}
                                    sx={{
                                        borderRadius: 3,
                                        px: 2,
                                        py: 1,
                                        textTransform: 'none',
                                        fontWeight: 500,
                                        transition: 'all 0.3s ease',
                                        ...(location.pathname === item.path
                                            ? {
                                                background: `linear-gradient(45deg, ${theme.palette.primary.main}, ${theme.palette.primary.dark})`,
                                                color: 'white',
                                                '&:hover': {
                                                    background: `linear-gradient(45deg, ${theme.palette.primary.dark}, ${theme.palette.primary.main})`,
                                                },
                                            }
                                            : {
                                                color: theme.palette.text.primary,
                                                '&:hover': {
                                                    backgroundColor: theme.palette.primary.light,
                                                    color: theme.palette.primary.dark,
                                                },
                                            }),
                                    }}
                                >
                                    {item.text}
                                </Button>
                            ))}
                        </Box>
                    )}
                </Toolbar>
            </AppBar>

            <Drawer
                variant="temporary"
                open={mobileOpen}
                onClose={handleDrawerToggle}
                ModalProps={{
                    keepMounted: true, // Better open performance on mobile.
                }}
                sx={{
                    display: { xs: 'block', md: 'none' },
                    '& .MuiDrawer-paper': {
                        boxSizing: 'border-box',
                        width: 250,
                        backgroundColor: theme.palette.background.paper,
                    },
                }}
            >
                {drawer}
            </Drawer>
        </>
    );
};

export default Navbar; 
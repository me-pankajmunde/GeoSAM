from setuptools import setup, find_packages

setup(
    name="geosam",
    version="0.1.0",
    description="Agriculture field boundary detection using SAM and satellite imagery",
    author="GeoSAM Team",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.12",
    install_requires=[
        "torch>=2.7.0",
        "torchvision>=0.22.0",
        "numpy>=1.24.0",
        "opencv-python>=4.8.0",
        "Pillow>=10.0.0",
        "transformers>=4.48.0",
        "rasterio>=1.3.0",
        "shapely>=2.0.0",
        "geojson>=3.0.0",
        "pyproj>=3.6.0",
        "geopandas>=0.14.0",
        "matplotlib>=3.7.0",
        "scikit-image>=0.21.0",
        "requests>=2.31.0",
        "click>=8.1.0",
        "python-dotenv>=1.0.0",
        "tqdm>=4.66.0",
        "scipy>=1.11.0",
        "gradio>=4.44.0",
        "huggingface_hub>=0.23.0",
        "folium>=0.17.0",
    ],
    entry_points={
        "console_scripts": [
            "geosam=geosam.cli:main",
        ],
    },
)

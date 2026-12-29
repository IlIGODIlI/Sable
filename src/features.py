"""The model's input columns, in the order it was trained on. Every other file imports them from here."""

TARGET = "Decision"

FEATURES = [
    "elevation", "slope", "aspect", "curvature",
    "plan_curvature", "profile_curvature",
    "twi", "tri", "spi", "fdr",
    "NDVI", "NDWI", "ARVI", "EVI", "GNDVI", "GRVI",
    "MSAVI", "SAVI", "BSI", "mNDMI", "mNDWI",
    "ASM", "Contrast", "Dissimilarity", "Energy",
    "Entropy", "GLCMCorrelation", "GLCMMean", "Homogeneity",
]

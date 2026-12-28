#!/usr/bin/env python
# Created by "Thieu" at 15:23, 10/08/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

__version__ = "1.2.1.dev0"

from xanfis.helpers.membership_family import (
    BaseMembership,
    BellMembership,
    GaussianMembership,
    GBellMembership,
    LinearMembership,
    PiShapedMembership,
    SigmoidMembership,
    SShapedMembership,
    TrapezoidalMembership,
    TriangularMembership,
    ZShapedMembership,
)
from xanfis.helpers.preprocessor import Data, DataTransformer
from xanfis.models.classic_anfis import AnfisClassifier, AnfisRegressor
from xanfis.models.gd_anfis import GdAnfisClassifier, GdAnfisRegressor
from xanfis.models.bio_anfis import BioAnfisClassifier, BioAnfisRegressor
from xanfis.models.deep_anfis import DeepAnfisClassifier, DeepAnfisRegressor
from xanfis.models.cluster_anfis import KMeansAnfisClassifier, KMeansAnfisRegressor
from xanfis.models.rls_anfis import RlsAnfisClassifier, RlsAnfisRegressor

__all__ = [
    "BaseMembership",
    "BellMembership",
    "GaussianMembership",
    "GBellMembership",
    "LinearMembership",
    "PiShapedMembership",
    "SigmoidMembership",
    "SShapedMembership",
    "TrapezoidalMembership",
    "TriangularMembership",
    "ZShapedMembership",
    "Data",
    "DataTransformer",
    "AnfisClassifier",
    "AnfisRegressor",
    "GdAnfisClassifier",
    "GdAnfisRegressor",
    "BioAnfisClassifier",
    "BioAnfisRegressor",
    "DeepAnfisClassifier",
    "DeepAnfisRegressor",
    "KMeansAnfisClassifier",
    "KMeansAnfisRegressor",
    "RlsAnfisClassifier",
    "RlsAnfisRegressor",
]

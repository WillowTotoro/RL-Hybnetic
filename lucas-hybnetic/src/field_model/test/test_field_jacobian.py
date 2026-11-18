"""Check field derivatives against the fitted model's exact angular harmonics."""

import math

import numpy as np
import pytest

from field_model.field_models import calculate_field_coil, calculate_field_jacobian
from field_model.multipole_model import field_from_index


def test_coil_polarity_at_workspace_center_preserves_gain():
    positive = calculate_field_coil(5.0, [0.0, 0.0, 0.0])
    # Sign-only correction: retain the existing approximately 1.614 mT/A gain.
    np.testing.assert_allclose(positive, [0.0, 0.0, 0.00807021205], rtol=1e-8)
    np.testing.assert_allclose(calculate_field_coil(-5.0, [0.0, 0.0, 0.0]), -positive)
    np.testing.assert_array_equal(calculate_field_coil(0.0, [0.0, 0.0, 0.0]), np.zeros(3))


@pytest.mark.parametrize('position', [[0.0, 0.0, 0.0], [0.02, -0.01, 0.03]])
@pytest.mark.parametrize('angles', [[0.0, 0.0, math.pi, math.pi],
                                    [0.3, -1.2, 2.4, 7.0]])
def test_jacobian_matches_exact_model_derivatives(position, angles):
    jacobian = calculate_field_jacobian(angles, 1.7, position)
    np.testing.assert_allclose(jacobian[:, 0], calculate_field_coil(1.0, position),
                               rtol=1e-10, atol=1e-12)
    for i, angle in enumerate(angles):
        # For B(theta) = A*cos(theta) + B*sin(theta) + C, the half
        # difference at theta +/- pi/2 is the exact derivative in T/rad.
        exact = (field_from_index(i, angle + math.pi / 2, position)
                 - field_from_index(i, angle - math.pi / 2, position)) / 2
        np.testing.assert_allclose(jacobian[:, i + 1], exact,
                                   rtol=2e-5, atol=1e-12)

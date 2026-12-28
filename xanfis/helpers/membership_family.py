#!/usr/bin/env python
# Created by "Thieu" at 22:53, 29/12/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from typing import Dict
import torch
import torch.nn as nn


class BaseMembership(nn.Module):
    """Base class for membership functions.

    This class defines the interface for all membership functions. Subclasses
    must implement the `forward` method to calculate membership values.
    """

    def __init__(self) -> None:
        super(BaseMembership, self).__init__()

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Calculate membership values for the given input tensor.

        Args:
            X (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Tensor of membership values of shape (batch_size, input_dim).

        Raises:
            NotImplementedError: If not implemented by subclass.
        """
        raise NotImplementedError("Subclasses must implement the forward method.")

    def get_parameters(self) -> Dict[str, torch.Tensor]:
        """
        Retrieve the current parameters of the membership function.

        Returns:
            Dict[str, torch.Tensor]: Dictionary containing parameter names and values.
        """
        return {name: param.data for name, param in self.named_parameters()}

    def __str__(self):
        return self.__class__.__name__

    def name(self):
        return self.__class__.__name__


class GaussianMembership(BaseMembership):
    """Gaussian membership function implementation."""

    def __init__(self, input_dim: int) -> None:
        """
        Initialize the Gaussian membership function.

        Args:
            input_dim (int): Number of input features.
        """
        super(GaussianMembership, self).__init__()
        self.centers = nn.Parameter(torch.randn(input_dim))  # Centers
        self.widths = nn.Parameter(torch.abs(torch.randn(input_dim)))  # Widths

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Calculate Gaussian membership values.

        Args:
            X (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Tensor of membership values of shape (batch_size, input_dim).
        """
        if getattr(self, "_legacy_widths", False):
            widths = self.widths.clamp_min(1e-8)
        else:
            widths = self.widths.abs().clamp_min(1e-6)
        return torch.exp(-((X - self.centers) ** 2) / (2 * widths ** 2))


class TrapezoidalMembership(BaseMembership):
    """Trapezoidal membership function implementation."""

    def __init__(self, input_dim: int) -> None:
        """
        Initialize the Trapezoidal membership function.

        Args:
            input_dim (int): Number of input features.
        """
        super().__init__()
        # Ta khởi tạo theo thứ tự rồi dùng sigmoid để đảm bảo đúng thứ tự a < b < c < d
        self.raw_params = nn.Parameter(torch.rand(4, input_dim))  # [a, b, c, d]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Calculate Trapezoidal membership values.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Tensor of membership values of shape (batch_size, input_dim).
        """
        a, b, c, d = self.raw_params.sort(dim=0).values
        up = ((x - a) / (b - a).clamp_min(1e-6)).clamp(0, 1)
        down = ((d - x) / (d - c).clamp_min(1e-6)).clamp(0, 1)
        return torch.minimum(up, down)


class TriangularMembership(BaseMembership):
    """Triangular membership function implementation."""

    def __init__(self, input_dim: int) -> None:
        """
        Initialize the Triangular membership function.

        Args:
            input_dim (int): Number of input features.
        """
        super(TriangularMembership, self).__init__()
        # Khởi tạo centers trong khoảng [0, 1] vì data của chúng ta cũng nằm trong khoảng này
        self.centers = nn.Parameter(torch.rand(input_dim))
        # Khởi tạo spread với giá trị dương và không quá nhỏ
        self.left_spread = nn.Parameter(torch.ones(input_dim) * 0.5)
        self.right_spread = nn.Parameter(torch.ones(input_dim) * 0.5)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Calculate Triangular membership values.

        Args:
            X (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Tensor of membership values of shape (batch_size, input_dim).
        """
        left_spread = torch.abs(self.left_spread) + 1e-4
        right_spread = torch.abs(self.right_spread) + 1e-4

        # Tính toán membership values
        left_side = (X - (self.centers - left_spread)) / left_spread
        right_side = ((self.centers + right_spread) - X) / right_spread

        # Sử dụng torch.relu thay vì torch.maximum để đảm bảo gradient flow tốt hơn
        return torch.minimum(torch.relu(left_side), torch.relu(right_side))


class SigmoidMembership(BaseMembership):
    """Sigmoid membership function implementation."""

    def __init__(self, input_dim: int) -> None:
        """
        Initialize the Sigmoid membership function.

        Args:
            input_dim (int): Number of input features.
        """
        super(SigmoidMembership, self).__init__()
        self.a = nn.Parameter(torch.randn(input_dim))  # Slope
        self.b = nn.Parameter(torch.randn(input_dim))  # Offset

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Calculate Sigmoid membership values.

        Args:
            X (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Tensor of membership values of shape (batch_size, input_dim).
        """
        return torch.sigmoid(self.a * (X - self.b))


class PiShapedMembership(BaseMembership):
    """
    Pi-shaped membership function implementation.

    This membership function is characterized by a rising edge, a plateau, and a falling edge,
    forming a shape similar to the Greek letter Pi (π).

    Args:
        input_dim (int): Number of input features.

    Attributes:
        a (nn.Parameter): Start of the rising edge.
        b (nn.Parameter): Start of the plateau.
        c (nn.Parameter): End of the plateau.
        d (nn.Parameter): End of the falling edge.
    """

    def __init__(self, input_dim):
        super().__init__()
        self.a = nn.Parameter(torch.rand(input_dim))  # Start of the ramp
        self.b = nn.Parameter(torch.rand(input_dim))  # Peak start
        self.c = nn.Parameter(torch.rand(input_dim))  # Peak end
        self.d = nn.Parameter(torch.rand(input_dim))  # End of the ramp

    def forward(self, x):
        a, b, c, d = torch.stack([self.a, self.b, self.c, self.d]).sort(dim=0).values
        ramp_up = (x - a) / (b - a + 1e-6)
        ramp_down = (d - x) / (d - c + 1e-6)
        rising_edge = torch.clamp(ramp_up, min=0.0, max=1.0)
        falling_edge = torch.clamp(ramp_down, min=0.0, max=1.0)
        return torch.min(rising_edge, falling_edge)


class GBellMembership(BaseMembership):
    """
    Generalized Bell-shaped membership function implementation.

    This membership function is defined by a smooth, symmetric bell curve.

    Args:
        input_dim (int): Number of input features.

    Attributes:
        a (nn.Parameter): Width of the bell curve.
        b (nn.Parameter): Slope of the bell curve.
        c (nn.Parameter): Center of the bell curve.
    """

    def __init__(self, input_dim):
        super().__init__()
        self.a = nn.Parameter(torch.rand(input_dim))  # Width
        self.b = nn.Parameter(torch.ones(input_dim))  # Slope
        self.c = nn.Parameter(torch.rand(input_dim))  # Center

    def forward(self, x):
        distance = (x - self.c).abs().clamp_min(1e-8) / self.a.abs().clamp_min(1e-6)
        return torch.sigmoid(-2 * self.b.abs() * distance.log())


class BellMembership(GBellMembership):
    """Alias for the generalized bell membership."""


def _s_curve(x, a, b):
    start, end = torch.minimum(a, b), torch.maximum(a, b)
    t = ((x - start) / (end - start).clamp_min(1e-6)).clamp(0, 1)
    return torch.where(t <= 0.5, 2 * t.square(), 1 - 2 * (1 - t).square())


class ZShapedMembership(BaseMembership):
    """
    Z-shaped membership function implementation.

    This membership function is characterized by a smooth transition from 1 to 0,
    forming a Z-like shape.

    Args:
        input_dim (int): Number of input features.

    Attributes:
        a (nn.Parameter): Start of the transition.
        b (nn.Parameter): End of the transition.
    """

    def __init__(self, input_dim):
        super().__init__()
        self.a = nn.Parameter(torch.rand(input_dim))  # Start
        self.b = nn.Parameter(torch.rand(input_dim))  # End

    def forward(self, x):
        return 1 - _s_curve(x, self.a, self.b)


class SShapedMembership(BaseMembership):
    """
    S-shaped membership function implementation.

    This membership function is characterized by a smooth transition from 0 to 1,
    forming an S-like shape.

    Args:
        input_dim (int): Number of input features.

    Attributes:
        a (nn.Parameter): Start of the transition.
        b (nn.Parameter): End of the transition.
    """

    def __init__(self, input_dim):
        super().__init__()
        self.a = nn.Parameter(torch.rand(input_dim))
        self.b = nn.Parameter(torch.rand(input_dim))

    def forward(self, x):
        return _s_curve(x, self.a, self.b)


class LinearMembership(BaseMembership):
    """
    Linear membership function implementation.

    This membership function is defined by a linear ramp between two points.

    Args:
        input_dim (int): Number of input features.

    Attributes:
        a (nn.Parameter): Start of the ramp.
        b (nn.Parameter): End of the ramp.
    """

    def __init__(self, input_dim):
        super().__init__()
        self.a = nn.Parameter(torch.rand(input_dim))
        self.b = nn.Parameter(torch.rand(input_dim))

    def forward(self, x):
        delta = self.b - self.a
        slope = (x - self.a) / torch.where(delta < 0, delta.clamp_max(-1e-6), delta.clamp_min(1e-6))
        return torch.clamp(slope, 0.0, 1.0)

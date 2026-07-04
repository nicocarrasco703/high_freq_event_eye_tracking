import numpy as np
from numpy.typing import NDArray


def get_ellipse_center(coeffs: NDArray) -> NDArray:
    A, B, C, D, E, F = coeffs

    delta = 4 * A * C - B ** 2
    if delta <= 0:
        raise ValueError("Not an ellipse.")

    x_c = (B * E - 2 * C * D) / delta
    y_c = (B * D - 2 * A * E) / delta
    return np.array([x_c, y_c])

def get_ellipse_params_from_equation(a, h, b, g, f, d):

    A, B, C, D, E, F = a, h, b, g, f, -1

    # center (xc, yc)
    delta = 4 * A * C - B**2
    if delta <= 0: # restriction is delta > 0 for an ellipse
        raise ValueError("The equation does not represent an ellipse.")

    xc = (B * E - 2 * C * D) / delta
    yc = (B * D - 2 * A * E) / delta
    center = (xc, yc)

    # rotation angle
    alpha_rad = 0.5 * np.arctan2(B, A - C)
    angle_deg = np.rad2deg(alpha_rad)


    # eigenvalues
    common_term = np.sqrt((A - C)**2 + B**2)
    lambda1 = ((A + C) + common_term)
    lambda2 = ((A + C) - common_term)

    numerador = 2 * (((A*E**2 - B*D*E + C*D**2)/delta) - F)


    # semi axes (r1, r2)
    r1 = np.sqrt(numerador / lambda1)
    r2 = np.sqrt(numerador / lambda2)
    axes = (r1, r2)

    # ellipse eccentricity
    eccentricity = np.sqrt(1 - (min(axes) / max(axes))**2)

    return center, axes, angle_deg, eccentricity

def ellipse_projection_distance(x, y, a, h, b, g, f, d=-1):
    """
    Calculate the distance from a point to the ellipse defined by the parameters.

    :param x: x-coordinate of the point in cartesian coordinates
    :param y: y-coordinate of the point in cartesian coordinates
    :param a, h, b, g, f, d: ellipse parameters

    :return: distance from the point to the ellipse, projected x and y coordinates on the ellipse
    """

    x_proj, y_proj = calculate_point_projection(a, h, b, g, f, x, y)
    distance = np.sqrt((x_proj - x) ** 2 + (y_proj - y) ** 2)
    return distance, x_proj, y_proj


def calculate_point_projection(a, h, b, g, f, x0, y0, tol=1e-6, max_iter=1000):
    """
    Calculates the projection of a point onto the ellipse using Lagrange multipliers.

    :param a, h, b, g, f: ellipse parameters
    :param x0: x-coordinate of the point in cartesian coordinates
    :param y0: y-coordinate of the point in cartesian coordinates
    :param tol: tolerance for convergence
    :param max_iter: maximum number of iterations

    :return: projected x and y coordinates on the ellipse
    """
    x, y = x0, y0

    for i in range(max_iter):
        # Calculate gradient of the constraint function
        grad_Fx = 2 * a * x + h * y + g
        grad_Fy = h * x + 2 * b * y + f

        # Calculate approximate Lagrange multiplier
        F = a * x ** 2 + h * x * y + b * y ** 2 + g * x + f * y - 1
        lambda_est = -F / (grad_Fx ** 2 + grad_Fy ** 2 + 1e-12)

        # Update position
        x_new = x + lambda_est * grad_Fx
        y_new = y + lambda_est * grad_Fy

        # Check convergence
        if np.sqrt((x_new - x) ** 2 + (y_new - y) ** 2) < tol:
            return np.array([x_new, y_new])

        x, y = x_new, y_new

    return np.array([x, y])
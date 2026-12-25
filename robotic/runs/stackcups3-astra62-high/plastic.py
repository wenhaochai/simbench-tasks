"""Radiance basis for the frosted plastic, evaluated on its actual surface."""
import numpy as np
from geometry import unit


def features(points, normals, local, local_normals, camera, hand, wrist,
             centers, cup_index, table, rt, rb, height, rotation):
    eye = unit(camera.eye - points)
    incidence = np.clip(np.sum(normals * eye, axis=1), 0, 1)
    fresnel = (1 - incidence)**2
    radius = np.linalg.norm(local[:, :2], axis=1)
    level = local[:, 2] / height
    cap = (level > .92) & ((radius < rt - .00015) | (local_normals[:, 2] > .55))
    interior = np.clip((rt - radius) / .006, 0, 1)
    rim = np.exp(-np.maximum(local[:, 2] - .001, 0) / .0022)
    lip = np.exp(-np.maximum(local[:, 2] - .002, 0) / .010)
    floor = np.exp(-np.maximum(0, points[:, 2] - table) / .076)
    key = np.clip(normals @ np.array([.35, -.66, .66]), -1, 1)

    # Diffuse occlusion and a broad reflection from the black wrist.
    shadow = np.zeros(len(points))
    reflection = np.zeros_like(shadow)
    vertical = np.zeros_like(shadow)
    reflected_ray = 2 * incidence[:, None] * normals - eye
    for offset, size in [([0, 0, .039], .047), ([0, 0, -.049], .045), ([-.081, -.033, .017], .037)]:
        ray = hand + wrist @ offset - points
        distance = np.sqrt(np.sum(ray**2, axis=1) + 1.e-10)
        direction = ray / distance[:, None]
        solid_angle = size**2 / (size**2 + distance**2)
        shadow += np.maximum(0, np.sum(normals * direction, axis=1)) * solid_angle
        alignment = np.sum(reflected_ray * direction, axis=1)
        reflection += solid_angle * np.exp(-3.1 * (1 - alignment))
        vertical += solid_angle * np.maximum(direction[:, 2], 0)**6

    bounce = np.zeros_like(shadow)
    behind = np.zeros_like(shadow)
    above = np.zeros_like(shadow)
    for i, center in enumerate(centers):
        if i == cup_index:
            continue
        ray = center - points
        distance = np.maximum(.0001, np.linalg.norm(ray, axis=1))
        direction = ray / distance[:, None]
        solid_angle = .042**2 / (.042**2 + distance**2)
        bounce += solid_angle * np.maximum(0, np.sum(normals * direction, axis=1))
        behind += solid_angle * np.maximum(0, -np.sum(eye * direction, axis=1))**2
        above += solid_angle * np.maximum(direction[:, 2], 0)

    common = [np.ones(len(points)), incidence, fresnel, key, normals[:, 0], normals[:, 1],
              shadow, reflection, vertical, bounce, behind, above, floor]
    wall_terms = common + [rim, rim*fresnel, lip, level, level*fresnel,
                           floor*incidence, np.exp(-((level-.97)/.045)**2)]
    cap_terms = common + [interior, interior*shadow, interior*reflection, interior*incidence,
                          (1-interior)*key, (radius/rt)**2]
    # The recessed end scatters more light at its far edge. A rounded
    # lip also presents a narrow highlight to the area light overhead.
    radial = (local[:, :2] / rt) @ rotation[:, :2].T
    across_view = np.sum(radial * eye, axis=1)
    across_key = radial @ np.array([.35, -.66, .66])
    crown = 1 - interior
    flat = np.clip((local_normals[:, 2] - .82) / .18, 0, 1)
    bevel = crown * (1-flat)
    overhead = np.clip(reflected_ray[:, 2], 0, 1)**3
    cap_terms += [across_view, across_key, crown*across_view, crown*across_key,
                  flat*crown, bevel*incidence, bevel*overhead, crown*fresnel]
    wall_terms += [overhead, rim*key, rim*overhead, floor*rim]
    # Light scattered through the lip has a short optical path. The broad
    # walls receive less cloth bounce as the shell moves away from the mat.
    lower_center = centers[cup_index] - rotation[:, 2] * height * .53
    elevation = 1 - np.exp(-max(0., lower_center[2] - table) / .075)
    lit = np.exp(-3 * vertical)
    lip_reflection = np.exp(-((local[:, 2] - .0037) / .0030)**2)
    plate_radius = radius / rt
    inner_fillet = np.exp(-((plate_radius - .858) / .044)**2)
    outer_fillet = np.exp(-((plate_radius - .98) / .023)**2)
    wall_terms += [elevation * lit, elevation * level * lit,
                   lip_reflection, lip_reflection * elevation]
    cap_terms += [elevation * lit, inner_fillet, inner_fillet * across_view,
                  outer_fillet, outer_fillet * across_view]
    return np.column_stack([term * ~cap for term in wall_terms] + [term * cap for term in cap_terms])

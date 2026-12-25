import numpy as np


class RobotMesh:
    def __init__(self, arm, name):
        self.arm = arm
        self.v, self.f, self.col, self.norm, self.w, sign, _ = arm.hand_asset()
        self.wsg = self.w * sign
        links = arm.links
        split, cut = int(links['split']), int(links['cut'])
        v, f, c, n = links['v'], links['f'], links['c'].astype('float32'), links['n']
        self.bodies = [(6, v[:split], f[:cut], c[:split], n[:split]),
                       (5, v[split:], f[cut:] - split, c[split:], n[split:])]

    def place(self, i):
        arm = self.arm
        v = self.v.copy()
        fraction = 1 - arm.g[i]
        v[:, 0] -= .0338 * fraction * self.wsg
        v[:, 2] += (-.005 * fraction + .0025 * np.sin(np.pi*arm.g[i])) * self.w
        parts = [(arm.world(v, i), self.f, self.col, self.norm @ arm.R[i].T)]
        for level, v, f, col, normal in self.bodies:
            rot, shift = arm.link_transforms[level]
            local = v @ rot[i].T + shift[i]
            parts.append((arm.world(local, i), f, col, normal @ rot[i].T @ arm.R[i].T))
        return parts

    @staticmethod
    def draw(raster, parts):
        for j, (v, faces, color, n) in enumerate(parts):
            if raster.color:
                # The length of a stored normal indicates how much illumination
                # is already present in the reconstructed surface color.
                weight = np.linalg.norm(n, axis=1, keepdims=True).clip(0, 1)
                normal = n / np.maximum(weight, .0001)
                eye = raster.cam.center - v
                eye /= np.linalg.norm(eye, axis=1, keepdims=True).clip(.0001)
                reflection = 2 * np.sum(normal * eye, axis=1, keepdims=True) * normal - eye
                key = np.maximum(0, normal @ [-.59, -.50, .635])
                fill = np.maximum(0, normal @ [.50, -.525, .689])
                brightness = 1 + weight * (-.29 + .23*key + .17*fill)[:, None]
                surface = color * brightness
                strip = np.maximum(0, reflection @ [-.837, .407, .366])**19
                overhead = np.maximum(0, reflection @ [-.55, -.42, .72])**13
                if j == 0:
                    dark = color[:, 1] < 54
                    surface[dark] *= [.78, .80, .68]
                    surface[~dark] *= 1 + weight[~dark] * np.array([.025, .0, -.035])
                    gloss = np.where(dark, .13, .82) * (56*strip + 41*overhead)
                else:
                    gold = color[:, 1] > 72
                    dome = np.maximum(0, reflection @ [-.62, .61, .49])**28
                    gloss = (68*strip + 15*overhead) + gold * (47*dome)
                tint = np.array([1.08, 1., .91])
                color = np.clip(surface + np.sqrt(weight) * gloss[:, None] * tint, 0, 255)
            raster.mesh(v, faces, color, 2)

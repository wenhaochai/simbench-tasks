# Fitted constants (see NOTES.md)
PARAMS = dict(
    # camera: centre C (m, robot base frame), Rodrigues world->camera, f, cx, cy, k1
    cam=[1.935782, -0.059079, 1.021165, 1.438496, 1.434659, -0.961180, 683.473934, 342.033116, 216.430197, 0.472173],
    box_dims=(0.1751, 0.1089, 0.1088),
    table_z=0.115,
    # hand mount on the flange and hand size
    mount_d=0.018465745183006383, mount_cx=-0.0527, mount_cy=-0.0290, mount_yaw=0.0173, mount_pitch=0.1794,
    hand_scale=1.339, spread=0.801,
    # physics
    box_mass=0.09745801862210242, mu_hand=1.1595240074775743, mu_table=0.6693006904564187,
    kp=3.5840971694644477, kv=0.05, fmax=0.8866046241286252, thumb_fmax=0.5049303054312448,
    lag=0.0,
)

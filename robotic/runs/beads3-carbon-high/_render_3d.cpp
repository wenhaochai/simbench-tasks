#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cstdint>

extern "C" {

struct ColTriV2 {
    double v[3][3];   // 3 vertices in World coordinates
    float vn[3][3];   // 3 vertex normals in World coordinates (if all 0, uses flat face normal)
    float col[3];     // base RGB in [0, 255]
    float spec;       // >=0: Phong specular strength; <-0.5: smooth 3D table surface; [-0.5, 0): unlit table decal (black frame / yellow sticker)
};

void render_frame_ssaa_v2(
    const double* Rc,
    const double* tc,
    double f_224, double cx_224, double cy_224,
    double z_near,
    double z_tbl,
    int use_bg_plate,
    const uint8_t* bg_plate_448,     // (448*448*3) for camera view
    const uint8_t* teal_albedo_224,  // (224*224*3) pure smooth teal lighting map (in recorded cam coords) for novel-view table!
    const double* Rc_rec,            // recorded camera Rc (for novel-view table albedo lookup)
    const double* tc_rec,            // recorded camera tc
    double f_rec, double cx_rec, double cy_rec,
    int n_tris,
    const ColTriV2* tris,
    int n_beads,
    const double* beads_W,
    const float* bead_variation,
    double r_bead_vis,
    double h_bead_vis,
    uint8_t* out_rgb_224
) {
    const int W = 448, H = 448;
    const double f = 2.0 * f_224;
    const double cx = 2.0 * cx_224;
    const double cy = 2.0 * cy_224;

    std::vector<float> zbuf(W * H, 1e9f);
    std::vector<float> cbuf(W * H * 3, 236.0f);
    std::vector<uint8_t> is_table_px(W * H, 0);

    double cam_W[3] = {
        -(Rc[0]*tc[0] + Rc[3]*tc[1] + Rc[6]*tc[2]),
        -(Rc[1]*tc[0] + Rc[4]*tc[1] + Rc[7]*tc[2]),
        -(Rc[2]*tc[0] + Rc[5]*tc[1] + Rc[8]*tc[2])
    };

    const double Lx = -0.10, Ly = 0.08, Lz = 0.9917;

    // 1. Initialize background
    if (use_bg_plate && bg_plate_448 != nullptr) {
        for (int i = 0; i < W * H * 3; ++i) cbuf[i] = (float)bg_plate_448[i];
        for (int y = 0; y < H; ++y) {
            double yn = (y - cy) / f;
            for (int x = 0; x < W; ++x) {
                if (y >= 2 * 188) continue; // bottom static base brackets stay in foreground/plate
                double xn = (x - cx) / f;
                double rWz = Rc[2]*xn + Rc[5]*yn + Rc[8];
                if (rWz < -1e-4) {
                    double lam = (z_tbl - cam_W[2]) / rWz;
                    if (lam > z_near) {
                        zbuf[y*W + x] = (float)lam;
                        is_table_px[y*W + x] = 1;
                    }
                }
            }
        }
    } else {
        for (int y = 0; y < H; ++y) {
            float g = 238.0f - 16.0f * ((float)y / H);
            for (int x = 0; x < W; ++x) {
                int idx = (y*W + x)*3;
                cbuf[idx+0] = g - 3.0f;
                cbuf[idx+1] = g + 1.0f;
                cbuf[idx+2] = g + 6.0f;
            }
        }
    }

    // 2. Smooth bilinear soft shadow map on Z = z_tbl
    const int SX = 210, SY = 240;
    const double sx_min = -0.25, sy_min = -0.85, s_cell = 0.005;
    std::vector<float> sh_raw(SX * SY, 0.0f);
    std::vector<float> sh_tmp(SX * SY, 0.0f);
    std::vector<float> sh_map(SX * SY, 0.0f);

    for (int i = 0; i < n_beads; ++i) {
        double bx = beads_W[3*i+0], by = beads_W[3*i+1], bz = beads_W[3*i+2];
        double dz = std::max(0.0, bz - z_tbl);
        int ix = (int)((bx - dz*(Lx/Lz) - sx_min) / s_cell);
        int iy = (int)((by - dz*(Ly/Lz) - sy_min) / s_cell);
        if (ix >= 0 && ix < SX && iy >= 0 && iy < SY) {
            sh_raw[iy*SX + ix] = std::min(0.14f, sh_raw[iy*SX + ix] + 0.11f);
        }
    }
    for (int k = 0; k < n_tris; ++k) {
        if (tris[k].spec < 0.0f) continue;
        double cz = (tris[k].v[0][2] + tris[k].v[1][2] + tris[k].v[2][2]) / 3.0;
        if (cz <= z_tbl + 0.002 || cz > z_tbl + 0.28) continue;
        // Sample 6 points on triangle
        const double bary[6][3] = {
            {1,0,0}, {0,1,0}, {0,0,1}, {0.333,0.333,0.334}, {0.5,0.5,0}, {0,0.5,0.5}
        };
        for (int q = 0; q < 6; ++q) {
            double px = bary[q][0]*tris[k].v[0][0] + bary[q][1]*tris[k].v[1][0] + bary[q][2]*tris[k].v[2][0];
            double py = bary[q][0]*tris[k].v[0][1] + bary[q][1]*tris[k].v[1][1] + bary[q][2]*tris[k].v[2][1];
            double pz = bary[q][0]*tris[k].v[0][2] + bary[q][1]*tris[k].v[1][2] + bary[q][2]*tris[k].v[2][2];
            double dz = std::max(0.0, pz - z_tbl);
            int ix = (int)((px - dz*(Lx/Lz) - sx_min) / s_cell);
            int iy = (int)((py - dz*(Ly/Lz) - sy_min) / s_cell);
            float att = (dz < 0.08) ? 0.10f : 0.05f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = ix + dx, ny = iy + dy;
                    if (nx >= 0 && nx < SX && ny >= 0 && ny < SY) {
                        sh_raw[ny*SX + nx] = std::min(0.15f, sh_raw[ny*SX + nx] + att);
                    }
                }
            }
        }
    }
    // Separable 5-tap Gaussian blur [1, 4, 6, 4, 1]/16 (twice for ultra-smooth softbox shadow!)
    const float kw[5] = {1.f/16.f, 4.f/16.f, 6.f/16.f, 4.f/16.f, 1.f/16.f};
    for (int pass = 0; pass < 2; ++pass) {
        const std::vector<float>& src = (pass == 0) ? sh_raw : sh_map;
        for (int y = 0; y < SY; ++y) {
            for (int x = 0; x < SX; ++x) {
                float s = 0.0f;
                for (int d = -2; d <= 2; ++d) s += kw[d+2] * src[y*SX + std::min(SX-1, std::max(0, x+d))];
                sh_tmp[y*SX + x] = s;
            }
        }
        for (int y = 0; y < SY; ++y) {
            for (int x = 0; x < SX; ++x) {
                float s = 0.0f;
                for (int d = -2; d <= 2; ++d) s += kw[d+2] * sh_tmp[std::min(SY-1, std::max(0, y+d))*SX + x];
                sh_map[y*SX + x] = s;
            }
        }
    }

    auto sample_shadow = [&](double wx, double wy) -> float {
        double gx = (wx - sx_min) / s_cell;
        double gy = (wy - sy_min) / s_cell;
        int ix = (int)std::floor(gx), iy = (int)std::floor(gy);
        if (ix < 0 || ix >= SX - 1 || iy < 0 || iy >= SY - 1) return 1.0f;
        float fx = (float)(gx - ix), fy = (float)(gy - iy);
        float s00 = sh_map[iy*SX + ix], s10 = sh_map[iy*SX + ix + 1];
        float s01 = sh_map[(iy+1)*SX + ix], s11 = sh_map[(iy+1)*SX + ix + 1];
        float val = (1.f-fy)*((1.f-fx)*s00 + fx*s10) + fy*((1.f-fx)*s01 + fx*s11);
        return 1.0f - val;
    };

    auto sample_teal_albedo = [&](double wx, double wy, float& r_out, float& g_out, float& b_out) {
        if (teal_albedo_224 == nullptr) {
            r_out = 22.f; g_out = 138.f; b_out = 162.f; return;
        }
        double zc = Rc_rec[6]*wx + Rc_rec[7]*wy + Rc_rec[8]*z_tbl + tc_rec[2];
        double u = 112.0, v = 112.0;
        if (zc > 0.05) {
            double xc = Rc_rec[0]*wx + Rc_rec[1]*wy + Rc_rec[2]*z_tbl + tc_rec[0];
            double yc = Rc_rec[3]*wx + Rc_rec[4]*wy + Rc_rec[5]*z_tbl + tc_rec[1];
            u = f_rec * (xc / zc) + cx_rec;
            v = f_rec * (yc / zc) + cy_rec;
        }
        u = std::min(215.0, std::max(8.0, u));
        v = std::min(176.0, std::max(10.0, v));
        int iu = (int)std::floor(u), iv = (int)std::floor(v);
        float fu = (float)(u - iu), fv = (float)(v - iv);
        int iu1 = std::min(223, iu + 1), iv1 = std::min(223, iv + 1);
        for (int c = 0; c < 3; ++c) {
            float c00 = teal_albedo_224[(iv*224 + iu)*3 + c];
            float c10 = teal_albedo_224[(iv*224 + iu1)*3 + c];
            float c01 = teal_albedo_224[(iv1*224 + iu)*3 + c];
            float c11 = teal_albedo_224[(iv1*224 + iu1)*3 + c];
            float val = (1.f-fv)*((1.f-fu)*c00 + fu*c10) + fv*((1.f-fu)*c01 + fu*c11);
            if (c==0) r_out = val; else if (c==1) g_out = val; else b_out = val;
        }
    };

    // 3. Rasterize 3D triangles with per-vertex Gouraud/Phong studio softbox lighting
    for (int k = 0; k < n_tris; ++k) {
        const ColTriV2& T = tris[k];
        double e1x = T.v[1][0] - T.v[0][0], e1y = T.v[1][1] - T.v[0][1], e1z = T.v[1][2] - T.v[0][2];
        double e2x = T.v[2][0] - T.v[0][0], e2y = T.v[2][1] - T.v[0][1], e2z = T.v[2][2] - T.v[0][2];
        double fnx = e1y*e2z - e1z*e2y, fny = e1z*e2x - e1x*e2z, fnz = e1x*e2y - e1y*e2x;
        double fnn = std::sqrt(fnx*fnx + fny*fny + fnz*fnz) + 1e-12;
        fnx /= fnn; fny /= fnn; fnz /= fnn;

        bool has_vn = (std::abs(T.vn[0][0]) + std::abs(T.vn[0][1]) + std::abs(T.vn[0][2])) > 0.1f;

        // Compute per-vertex lit RGB
        float vcol[3][3];
        for (int vi = 0; vi < 3; ++vi) {
            if (T.spec < 0.0f) {
                vcol[vi][0] = T.col[0]; vcol[vi][1] = T.col[1]; vcol[vi][2] = T.col[2];
                continue;
            }
            double nx = has_vn ? T.vn[vi][0] : fnx;
            double ny = has_vn ? T.vn[vi][1] : fny;
            double nz = has_vn ? T.vn[vi][2] : fnz;
            double vx_c = cam_W[0] - T.v[vi][0], vy_c = cam_W[1] - T.v[vi][1], vz_c = cam_W[2] - T.v[vi][2];
            double vlen = std::sqrt(vx_c*vx_c + vy_c*vy_c + vz_c*vz_c) + 1e-12;
            vx_c /= vlen; vy_c /= vlen; vz_c /= vlen;
            if (!has_vn && (nx*vx_c + ny*vy_c + nz*vz_c < 0.0)) { nx = -nx; ny = -ny; nz = -nz; }

            double ndotl = nx*Lx + ny*Ly + nz*Lz;
            // Bright wrap-around studio softbox lighting (hemispherical wrap: 0.5*(ndotl+1))!
            float wrap = (float)(0.5 * (ndotl + 1.0));
            float diff_scale = 0.72f + 0.32f * wrap;

            double hx = Lx + vx_c, hy = Ly + vy_c, hz = Lz + vz_c;
            double hn = std::sqrt(hx*hx + hy*hy + hz*hz) + 1e-12;
            hx /= hn; hy /= hn; hz /= hn;
            double ndoth = std::max(0.0, nx*hx + ny*hy + nz*hz);
            float sp_term = T.spec * (float)std::pow(ndoth, 20.0) * 230.0f;

            for (int c = 0; c < 3; ++c) {
                vcol[vi][c] = std::min(255.0f, T.col[c] * diff_scale + sp_term);
            }
        }

        bool is_tbl_tri = (T.spec < -0.5f);

        double pc[3][3];
        int n_ab = 0;
        for (int v = 0; v < 3; ++v) {
            double xw = T.v[v][0], yw = T.v[v][1], zw = T.v[v][2];
            pc[v][0] = Rc[0]*xw + Rc[1]*yw + Rc[2]*zw + tc[0];
            pc[v][1] = Rc[3]*xw + Rc[4]*yw + Rc[5]*zw + tc[1];
            pc[v][2] = Rc[6]*xw + Rc[7]*yw + Rc[8]*zw + tc[2];
            if (pc[v][2] >= z_near) n_ab++;
        }
        if (n_ab == 0) continue;

        double poly[4][3], poly_w[4][3];
        float poly_c[4][3];
        int n_poly = 0;
        if (n_ab == 3) {
            for (int v = 0; v < 3; ++v) {
                for (int d=0; d<3; ++d) { poly[v][d] = pc[v][d]; poly_w[v][d] = T.v[v][d]; poly_c[v][d] = vcol[v][d]; }
            }
            n_poly = 3;
        } else {
            for (int i = 0; i < 3; ++i) {
                int j = (i + 1) % 3;
                bool inA = pc[i][2] >= z_near, inB = pc[j][2] >= z_near;
                if (inA && inB) {
                    for (int d=0; d<3; ++d) { poly[n_poly][d] = pc[j][d]; poly_w[n_poly][d] = T.v[j][d]; poly_c[n_poly][d] = vcol[j][d]; }
                    n_poly++;
                } else if (inA && !inB) {
                    double s = (z_near - pc[i][2]) / (pc[j][2] - pc[i][2]);
                    for (int d=0; d<3; ++d) {
                        poly[n_poly][d] = pc[i][d] + s*(pc[j][d]-pc[i][d]);
                        poly_w[n_poly][d] = T.v[i][d] + s*(T.v[j][d]-T.v[i][d]);
                        poly_c[n_poly][d] = vcol[i][d] + (float)s*(vcol[j][d]-vcol[i][d]);
                    }
                    n_poly++;
                } else if (!inA && inB) {
                    double s = (z_near - pc[i][2]) / (pc[j][2] - pc[i][2]);
                    for (int d=0; d<3; ++d) {
                        poly[n_poly][d] = pc[i][d] + s*(pc[j][d]-pc[i][d]);
                        poly_w[n_poly][d] = T.v[i][d] + s*(T.v[j][d]-T.v[i][d]);
                        poly_c[n_poly][d] = vcol[i][d] + (float)s*(vcol[j][d]-vcol[i][d]);
                    }
                    n_poly++;
                    for (int d=0; d<3; ++d) { poly[n_poly][d] = pc[j][d]; poly_w[n_poly][d] = T.v[j][d]; poly_c[n_poly][d] = vcol[j][d]; }
                    n_poly++;
                }
            }
        }

        double u[4], v_px[4], inv_z[4];
        double umin = 1e9, umax = -1e9, vmin = 1e9, vmax = -1e9;
        for (int i = 0; i < n_poly; ++i) {
            inv_z[i] = 1.0 / poly[i][2];
            u[i] = f * poly[i][0] * inv_z[i] + cx;
            v_px[i] = f * poly[i][1] * inv_z[i] + cy;
            if (u[i] < umin) umin = u[i];
            if (u[i] > umax) umax = u[i];
            if (v_px[i] < vmin) vmin = v_px[i];
            if (v_px[i] > vmax) vmax = v_px[i];
        }
        if (umax < 0.0 || umin >= W - 0.5 || vmax < 0.0 || vmin >= H - 0.5) continue;
        int x0 = std::max(0, (int)std::floor(umin)), x1 = std::min(W - 1, (int)std::ceil(umax));
        int y0 = std::max(0, (int)std::floor(vmin)), y1 = std::min(H - 1, (int)std::ceil(vmax));

        for (int ti = 1; ti < n_poly - 1; ++ti) {
            double ax = u[0], ay = v_px[0], bx_p = u[ti], by_p = v_px[ti], cx_p = u[ti+1], cy_p = v_px[ti+1];
            double area = (bx_p - ax)*(cy_p - ay) - (by_p - ay)*(cx_p - ax);
            if (std::abs(area) < 1e-6) continue;
            double inv_area = 1.0 / area;
            for (int y = y0; y <= y1; ++y) {
                double py = (double)y;
                for (int x = x0; x <= x1; ++x) {
                    double px = (double)x;
                    double w0 = ((bx_p - px)*(cy_p - py) - (by_p - py)*(cx_p - px)) * inv_area;
                    double w1 = ((cx_p - px)*(ay - py)   - (cy_p - py)*(ax - px))   * inv_area;
                    double w2 = 1.0 - w0 - w1;
                    if (w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4) {
                        double iz = w0*inv_z[0] + w1*inv_z[ti] + w2*inv_z[ti+1];
                        float z_depth = (float)(1.0 / iz);
                        int pidx = y*W + x;
                        if (z_depth < zbuf[pidx]) {
                            zbuf[pidx] = z_depth;
                            if (is_tbl_tri) {
                                double wx_i = (w0*poly_w[0][0]*inv_z[0] + w1*poly_w[ti][0]*inv_z[ti] + w2*poly_w[ti+1][0]*inv_z[ti+1]) * z_depth;
                                double wy_i = (w0*poly_w[0][1]*inv_z[0] + w1*poly_w[ti][1]*inv_z[ti] + w2*poly_w[ti+1][1]*inv_z[ti+1]) * z_depth;
                                float tr, tg, tb;
                                sample_teal_albedo(wx_i, wy_i, tr, tg, tb);
                                float sh_fac = sample_shadow(wx_i, wy_i);
                                cbuf[pidx*3 + 0] = tr * sh_fac;
                                cbuf[pidx*3 + 1] = tg * sh_fac;
                                cbuf[pidx*3 + 2] = tb * sh_fac;
                            } else {
                                float cr = (float)(w0*poly_c[0][0] + w1*poly_c[ti][0] + w2*poly_c[ti+1][0]);
                                float cg = (float)(w0*poly_c[0][1] + w1*poly_c[ti][1] + w2*poly_c[ti+1][1]);
                                float cb = (float)(w0*poly_c[0][2] + w1*poly_c[ti][2] + w2*poly_c[ti+1][2]);
                                cbuf[pidx*3 + 0] = cr;
                                cbuf[pidx*3 + 1] = cg;
                                cbuf[pidx*3 + 2] = cb;
                            }
                            is_table_px[pidx] = 0;
                        }
                    }
                }
            }
        }
    }

    if (use_bg_plate) {
        for (int y = 0; y < H; ++y) {
            double yn = (y - cy) / f;
            for (int x = 0; x < W; ++x) {
                int pidx = y*W + x;
                if (!is_table_px[pidx]) continue;
                double lam = zbuf[pidx];
                double xn = (x - cx) / f;
                double wx_i = cam_W[0] + lam * (Rc[0]*xn + Rc[3]*yn + Rc[6]);
                double wy_i = cam_W[1] + lam * (Rc[1]*xn + Rc[4]*yn + Rc[7]);
                float sh_fac = sample_shadow(wx_i, wy_i);
                cbuf[pidx*3 + 0] *= sh_fac;
                cbuf[pidx*3 + 1] *= sh_fac;
                cbuf[pidx*3 + 2] *= sh_fac;
            }
        }
    }

    // 4. Render 3D Shaded Craft Beads
    for (int i = 0; i < n_beads; ++i) {
        double xw = beads_W[3*i+0], yw = beads_W[3*i+1], zw = beads_W[3*i+2];
        double zc = Rc[6]*xw + Rc[7]*yw + Rc[8]*zw + tc[2];
        if (zc <= z_near) continue;
        double xc = Rc[0]*xw + Rc[1]*yw + Rc[2]*zw + tc[0];
        double yc = Rc[3]*xw + Rc[4]*yw + Rc[5]*zw + tc[1];
        double inv_z = 1.0 / zc;
        double u0 = f * xc * inv_z + cx;
        double v0 = f * yc * inv_z + cy;
        double view_cos_z = std::abs(Rc[8]);
        double r_eff_x = f * r_bead_vis * inv_z;
        double r_eff_y = f * (r_bead_vis * view_cos_z + 0.55 * h_bead_vis * std::sqrt(std::max(0.0, 1.0 - view_cos_z*view_cos_z))) * inv_z;
        int rx_px = std::max(1, (int)std::ceil(r_eff_x));
        int ry_px = std::max(1, (int)std::ceil(r_eff_y));
        if (u0 + rx_px < 0 || u0 - rx_px >= W || v0 + ry_px < 0 || v0 - ry_px >= H) continue;

        int xmin = std::max(0, (int)std::floor(u0 - rx_px)), xmax = std::min(W - 1, (int)std::ceil(u0 + rx_px));
        int ymin = std::max(0, (int)std::floor(v0 - ry_px)), ymax = std::min(H - 1, (int)std::ceil(v0 + ry_px));

        float var = bead_variation[i];
        float base_r = 242.0f + 10.0f * var;
        float base_g = 16.0f  + 5.0f * var;
        float base_b = 21.0f  + 5.0f * var;

        double inv_rx = 1.0 / (r_eff_x + 1e-6), inv_ry = 1.0 / (r_eff_y + 1e-6);

        for (int y = ymin; y <= ymax; ++y) {
            double ny_s = (y - v0) * inv_ry;
            for (int x = xmin; x <= xmax; ++x) {
                double nx_s = (x - u0) * inv_rx;
                double r2 = nx_s*nx_s + ny_s*ny_s;
                if (r2 <= 1.0) {
                    double nz_s = std::sqrt(std::max(0.0, 1.0 - r2));
                    float z_pix = (float)(zc - nz_s * r_bead_vis);
                    int pidx = y*W + x;
                    if (z_pix < zbuf[pidx]) {
                        zbuf[pidx] = z_pix;
                        float light = 0.72f + 0.30f * (float)nz_s - 0.10f * (float)ny_s - 0.06f * (float)nx_s;
                        if (r2 > 0.72) light *= (float)(1.0 - 0.18 * (r2 - 0.72) / 0.28);
                        if (r2 < 0.06) light *= 0.88f;
                        float spec = (float)std::pow(std::max(0.0, -0.20*nx_s - 0.30*ny_s + 0.93*nz_s), 20.0) * 24.0f;
                        cbuf[pidx*3 + 0] = std::min(255.0f, std::max(0.0f, base_r * light + spec));
                        cbuf[pidx*3 + 1] = std::min(255.0f, std::max(0.0f, base_g * light + spec * 0.65f));
                        cbuf[pidx*3 + 2] = std::min(255.0f, std::max(0.0f, base_b * light + spec * 0.65f));
                    }
                }
            }
        }
    }

    for (int y = 0; y < 224; ++y) {
        for (int x = 0; x < 224; ++x) {
            int i00 = ((2*y)*W + (2*x))*3, i01 = ((2*y)*W + (2*x+1))*3;
            int i10 = ((2*y+1)*W + (2*x))*3, i11 = ((2*y+1)*W + (2*x+1))*3;
            int oidx = (y*224 + x)*3;
            for (int c = 0; c < 3; ++c) {
                float avg = 0.25f * (cbuf[i00+c] + cbuf[i01+c] + cbuf[i10+c] + cbuf[i11+c]);
                out_rgb_224[oidx + c] = (uint8_t)std::min(255, std::max(0, (int)std::round(avg)));
            }
        }
    }
}

} // extern "C"

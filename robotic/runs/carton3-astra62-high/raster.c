#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    float x, y, q;
    float color[3];
    float u, v;
} Screen;

static inline float clamp(float value, float low, float high) {
    return fminf(fmaxf(value, low), high);
}

static inline void transform(const double *m, double x, double y, double z, double *out) {
    for (int i = 0; i < 3; ++i)
        out[i] = m[4*i]*x + m[4*i+1]*y + m[4*i+2]*z + m[4*i+3];
}

static float visibility(const double *camera, const float *map, int width, int height, double *world) {
    if (!map) return 1;
    double p[3];
    transform(camera, world[0], world[1], world[2], p);
    if (p[2] <= .015) return 1;
    float x = camera[12]*p[0]/p[2] + camera[13];
    float y = camera[12]*p[1]/p[2] + camera[14];
    if (x < 20 || y < 20 || x >= width-20 || y >= height-20) return 1;
    float limit = 1.f/(p[2]-.0055);
    float central = map[(int)y*width+(int)x];
    float separation = central > limit ? p[2]-1.f/central : .023f;
    int radius = (int)clamp(2.f+.31f*separation*camera[12]/p[2],2,18);
    int covered = 0;
    for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i)
            covered += map[((int)y+j*radius)*width+(int)x+i*radius] > limit;
    return 1.f - covered/9.f;
}

static void map_texture(float *color, float x, float y, const uint8_t *tex, int w, int h) {
    x = clamp(x*(w-1), 0, w-1.001f);
    y = clamp(y*(h-1), 0, h-1.001f);
    int ix = x, iy = y;
    x -= ix;
    y -= iy;
    const uint8_t *p = tex + 3*(w*iy + ix);
    for (int k = 0; k < 3; ++k) {
        float upper = (1-x)*p[k] + x*p[k+3];
        float lower = (1-x)*p[k+3*w] + x*p[k+3*w+3];
        color[k] *= ((1-y)*upper + y*lower)/255.f;
    }
}

/* Residual irradiance of the robot materials in the fixed room. The coefficients
   are a quadratic expansion in the world surface normal, in BGR units. */
static const float response[4][9][3] = {
    { /* shell */
{7.65f,9.59f,8.17f},{-1.55f,-1.06f,-1.37f},{-1.21f,9.07f,10.76f},{-7.87f,-6.65f,-5.23f},{0.57f,7.21f,7.36f},{-6.90f,-5.64f,-4.75f},{12.24f,5.51f,4.00f},{-1.62f,-3.66f,-3.47f},{-0.10f,-1.32f,-1.39f}
    },
    { /* alloy */
{11.55f,10.03f,11.95f},{12.88f,15.45f,15.88f},{-2.52f,7.22f,11.47f},{-8.87f,-7.27f,-8.88f},{-1.78f,7.43f,9.12f},{9.41f,13.72f,13.26f},{-0.70f,4.10f,8.72f},{-4.81f,-2.77f,-0.54f},{3.56f,5.74f,6.98f}
    },
    { /* servo */
{-2.80f,-9.72f,-11.41f},{-6.42f,-6.51f,-7.07f},{4.17f,3.25f,3.65f},{-4.76f,-4.45f,-4.86f},{2.54f,3.85f,4.14f},{-5.76f,-5.25f,-5.86f},{1.01f,4.48f,4.88f},{-1.83f,-1.17f,-1.26f},{-2.39f,-2.22f,-2.03f}
    },
    { /* pad */
{15.36f,12.31f,8.70f},{-7.14f,-6.42f,-6.39f},{11.47f,15.59f,16.21f},{-24.14f,-24.13f,-24.39f},{8.13f,6.82f,6.90f},{-20.19f,-17.60f,-16.72f},{-4.74f,4.01f,6.13f},{-6.48f,-4.21f,-3.76f},{2.87f,4.48f,4.15f}
    }
};

static void robot_light(int material, const float *normal, const float *albedo, float *offset) {
    if (!material) return;
    int index = material-1;
    float weight = .8f;
    if (material==1) {
        float gray = (albedo[0]+albedo[1]+albedo[2])/3.f;
        index = gray>217.f ? 0 : 1;
        if (gray<133.f) weight *= clamp((gray-66.f)/67.f,0.f,1.f);
    } else if (material==3) {
        weight *= clamp((105.f-albedo[1])/42.f,0.f,1.f);
    }
    float x=normal[0], y=normal[1], z=normal[2];
    float basis[9] = {1.f,x,y,z,x*y,x*z,y*z,x*x-y*y,3.f*z*z-1.f};
    for (int j=0; j<9; ++j)
        for (int k=0; k<3; ++k)
            offset[k] += weight*basis[j]*response[index][j][k];
}

/* Depth and all interpolated attributes use reciprocal camera depth. */
void render(int h, int w, uint8_t *image, float *depth, uint8_t *ids, int object,
            const float *vertex, int nv, const int32_t *triangle, int nt, const double *pose,
            const double *camera, const uint8_t *texture, int th, int tw, float shine, float level,
            const double *light_camera, const float *shadow, int light_w, int light_h, int material) {
    Screen *pts = malloc(sizeof(Screen)*nv);
    if (!pts) return;
    for (int i = 0; i < nv; ++i, vertex += 11) {
        double world[3], cam[3];
        transform(pose, vertex[0], vertex[1], vertex[2], world);
        transform(camera, world[0], world[1], world[2], cam);
        Screen *s = pts+i;
        s->q = 1.f/cam[2];
        s->x = camera[12]*cam[0]*s->q + camera[13];
        s->y = camera[12]*cam[1]*s->q + camera[14];
        if (!image) continue;
        float n[3];
        for (int j = 0; j < 3; ++j)
            n[j] = pose[4*j]*vertex[3] + pose[4*j+1]*vertex[4] + pose[4*j+2]*vertex[5];
        float lit = visibility(light_camera, shadow, light_w, light_h, world);
        float diffuse = .38f*n[0] - .45f*n[1] + .808f*n[2];
        float ambient = .80f + .065f*n[2] - .033f*n[1];
        float brightness = ambient*(.94f+.06f*lit) + .19f*lit*fmaxf(0, diffuse);
        if (texture) {
            /* The measured paper irradiance includes diffuse room light. Only the
               directional part can be lost to a passing finger or arm link. */
            brightness = (ambient+.19f*fmaxf(0,diffuse))*(1.f-.105f*fmaxf(0,diffuse)*(1.f-lit));
        }
        float spec = fmaxf(0, .64f*n[0]-.37f*n[1]+.67f*n[2]);
        spec *= spec; spec *= spec; spec *= spec; spec *= spec;
        float offset[3] = {0,0,0};
        robot_light(material,n,vertex+6,offset);
        for (int k = 0; k < 3; ++k)
            s->color[k] = s->q*(vertex[k+6]*brightness*level + spec*shine*lit + offset[k]*(.90f+.10f*lit));
        s->u = s->q*vertex[9];
        s->v = s->q*vertex[10];
    }
    for (int i = 0; i < nt; ++i, triangle += 3) {
        const Screen a = pts[triangle[0]], b = pts[triangle[1]], c = pts[triangle[2]];
        if (a.q <= 0 || b.q <= 0 || c.q <= 0) continue;
        float dx = b.x-a.x, dy = b.y-a.y, ex = c.x-a.x, ey = c.y-a.y;
        float det = dx*ey - ex*dy;
        if (fabsf(det) < 1e-7f) continue;
        int x0 = clamp(ceilf(fminf(a.x, fminf(b.x,c.x))-.5f),0,w);
        int x1 = clamp(floorf(fmaxf(a.x, fmaxf(b.x,c.x))-.5f),-1,w-1);
        int y0 = clamp(ceilf(fminf(a.y, fminf(b.y,c.y))-.5f),0,h);
        int y1 = clamp(floorf(fmaxf(a.y, fmaxf(b.y,c.y))-.5f),-1,h-1);
        float du = ey/det, dv = -dy/det;
        for (int y = y0; y <= y1; ++y) {
            float fx = x0+.5f-a.x, fy = y+.5f-a.y;
            float u = (ey*fx-ex*fy)/det, v = (dx*fy-dy*fx)/det;
            for (int x = x0; x <= x1; ++x, u += du, v += dv) {
                float t = 1.f-u-v;
                if (t < -.00001f || u < -.00001f || v < -.00001f) continue;
                int j = y*w+x;
                float q = a.q*t+b.q*u+c.q*v;
                if (q <= depth[j]) continue;
                depth[j] = q;
                ids[j] = object;
                if (!image) continue;
                float z = 1.f/q, color[3];
                for (int k = 0; k < 3; ++k)
                    color[k] = (a.color[k]*t+b.color[k]*u+c.color[k]*v)*z;
                if (texture)
                    map_texture(color, (a.u*t+b.u*u+c.u*v)*z, (a.v*t+b.v*u+c.v*v)*z, texture, tw, th);
                for (int k = 0; k < 3; ++k)
                    image[3*j+k] = (uint8_t)clamp(color[k], 0, 255);
            }
        }
    }
    free(pts);
}

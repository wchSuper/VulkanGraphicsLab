#version 450

layout(push_constant) uniform PC {
    mat4 mvp;
    vec4 bmin;
    vec4 bmax;
    vec4 color;
} pc;

layout(location = 0) out vec4 vColor;

vec3 corner(int ix, int iy, int iz) {
    return vec3(
        (ix == 0) ? pc.bmin.x : pc.bmax.x,
        (iy == 0) ? pc.bmin.y : pc.bmax.y,
        (iz == 0) ? pc.bmin.z : pc.bmax.z
    );
}

// 12 edges => 24 vertices (line list)
// Each edge is expressed as two corner indices (ix,iy,iz)
void edgeVertex(int e, int end, out vec3 p) {
    // corners are addressed by (x,y,z) bits
    // Edges:
    // bottom (z=0): (000-100),(100-110),(110-010),(010-000)
    // top    (z=1): (001-101),(101-111),(111-011),(011-001)
    // vertical:     (000-001),(100-101),(110-111),(010-011)

    int ix0, iy0, iz0;
    int ix1, iy1, iz1;

    if (e == 0) { ix0=0;iy0=0;iz0=0; ix1=1;iy1=0;iz1=0; }
    else if (e == 1) { ix0=1;iy0=0;iz0=0; ix1=1;iy1=1;iz1=0; }
    else if (e == 2) { ix0=1;iy0=1;iz0=0; ix1=0;iy1=1;iz1=0; }
    else if (e == 3) { ix0=0;iy0=1;iz0=0; ix1=0;iy1=0;iz1=0; }

    else if (e == 4) { ix0=0;iy0=0;iz0=1; ix1=1;iy1=0;iz1=1; }
    else if (e == 5) { ix0=1;iy0=0;iz0=1; ix1=1;iy1=1;iz1=1; }
    else if (e == 6) { ix0=1;iy0=1;iz0=1; ix1=0;iy1=1;iz1=1; }
    else if (e == 7) { ix0=0;iy0=1;iz0=1; ix1=0;iy1=0;iz1=1; }

    else if (e == 8) { ix0=0;iy0=0;iz0=0; ix1=0;iy1=0;iz1=1; }
    else if (e == 9) { ix0=1;iy0=0;iz0=0; ix1=1;iy1=0;iz1=1; }
    else if (e == 10) { ix0=1;iy0=1;iz0=0; ix1=1;iy1=1;iz1=1; }
    else { ix0=0;iy0=1;iz0=0; ix1=0;iy1=1;iz1=1; }

    p = (end == 0) ? corner(ix0,iy0,iz0) : corner(ix1,iy1,iz1);
}

void main() {
    int idx = gl_VertexIndex;
    int e = idx / 2;
    int end = idx % 2;

    vec3 p;
    edgeVertex(e, end, p);

    vColor = pc.color;
    gl_Position = pc.mvp * vec4(p, 1.0);
}

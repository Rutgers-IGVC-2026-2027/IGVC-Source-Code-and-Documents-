#include <algorithm>
#include <cmath>
#include <cstdint>

// Plain C ABI. All arrays are native-endian, contiguous float32 or int32.
// The NumPy implementation remains the fallback and reference.
extern "C" void lane_score(
    int n, int stations, int raster_cells,
    const float* models, const int32_t* left, const int32_t* right,
    const int32_t* center, const int32_t* inner_right,
    const int32_t* inner_left, const float* cosine, const float* sine,
    const float* field_cos, const float* field_sin, const float* recency,
    const float* proximity, const float* intrusion, const float* weights,
    const float* prior, float* out) {
  for (int i = 0; i < n; ++i) {
    float ls = 0.0f, rs = 0.0f, in = 0.0f, near = 0.0f;
    const int row = i * stations;
    for (int j = 0; j < stations; ++j) {
      const int at = row + j;
      const int a = left[at] < 0 ? raster_cells : left[at];
      const int b = right[at] < 0 ? raster_cells : right[at];
      const float ca = cosine[at], sa = sine[at];
      float al = (field_cos[a] * ca - field_sin[a] * sa - 0.05f) / 0.95f;
      float ar = (field_cos[b] * ca - field_sin[b] * sa - 0.05f) / 0.95f;
      al = std::max(0.0f, al) * proximity[a] * recency[a];
      ar = std::max(0.0f, ar) * proximity[b] * recency[b];
      ls += al * weights[j];
      rs += ar * weights[j];
      if (j < 8) near = std::max(near, std::max(al, ar));
      const int c = center[at] < 0 ? raster_cells : center[at];
      const int d = inner_right[at] < 0 ? raster_cells : inner_right[at];
      const int e = inner_left[at] < 0 ? raster_cells : inner_left[at];
      in += std::max(intrusion[c], std::max(intrusion[d], intrusion[e]));
    }
    const float paired = std::min(ls, rs);
    const float* m = models + 5 * i;
    const float h=m[0], d=m[1], k=m[2], onset=m[3], w=m[4];
    float score = ls + rs + 0.68f * paired + 0.4f * near - 1.5f * in;
    score -= 0.25f * std::abs(d) + 0.20f * std::abs(h) + 0.30f * std::abs(w - 3.6f);
    if (prior) {
      const float ph=prior[0], pd=prior[1], pk=prior[2], po=prior[3], pw=prior[4];
      float continuity = 1.55f * std::abs(d-pd) + 1.9f * std::abs(h-ph) + 0.46f * std::abs(w-pw);
      const float effective_k = k * std::clamp(1.0f - onset/4.0f, 0.0f, 1.0f);
      const float prior_k = pk * std::clamp(1.0f - po/4.0f, 0.0f, 1.0f);
      continuity += 2.4f * std::abs(effective_k - prior_k);
      score -= continuity / (1.0f + 0.27f * paired);
    }
    out[i] = 0.5f*w*std::abs(k) > 0.87f ? -INFINITY : score;
  }
}

// The feedback integrator used for terminal approaches. Each trajectory is
// independent; the Python judge and the registered collision checks remain separate.
extern "C" void finish_rollouts(int paths, int steps, double dt, double step,
    double gx, double gy, double h, double vn, double wn,
    const double* speeds, const double* offsets, const double* presets,
    double* x, double* y, double* theta, double* first) {
  const double nx = std::cos(h), ny = std::sin(h);
  for (int i = 0; i < paths; ++i) {
    const int start = i * steps;
    x[start] = y[start] = theta[start] = 0.0;
    double v = vn, w = wn;
    for (int j = 1; j < steps; ++j) {
      const int at = start + j;
      const double px = x[at-1], py = y[at-1], yaw = theta[at-1];
      const double ahead = (px-gx)*nx + (py-gy)*ny;
      const double lateral = -(px-gx)*ny + (py-gy)*nx;
      double goal = h + std::clamp(std::atan2(offsets[i]-lateral,
                                  std::max(1.0,1.0-ahead)), -.28, .28);
      if (presets[i] != 0.0) {
        const double mix = std::clamp((1.10-std::hypot(px,py))/.4,0.0,1.0);
        goal += mix*(h+presets[i]-goal);
      }
      const double diff = goal-yaw;
      const double err = std::atan2(std::sin(diff),std::cos(diff));
      double demand = std::clamp(2.2*err,-.5,.5);
      const double t = j==1 ? dt : step;
      if (j==1) {
        demand=std::clamp(demand,wn-2.0*t,wn+2.0*t);
        first[i]=demand;
      }
      const double nextw=std::clamp(demand,w-2.0*t,w+2.0*t);
      const double nextv=std::min(v+.8*t,std::max(v-1.2*t,speeds[i]));
      const double turn=.5*(w+nextw)*t, mid=yaw+turn*.5, travel=.5*(v+nextv)*t;
      x[at]=px+travel*std::cos(mid); y[at]=py+travel*std::sin(mid);
      theta[at]=yaw+turn; v=nextv; w=nextw;
    }
  }
}

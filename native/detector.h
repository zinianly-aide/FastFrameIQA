#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Stable v1 C ABI. All buffers are caller-owned. No permissions or I/O. */
enum FFFormat { FF_GRAY=1, FF_BGR=3, FF_BGRA=4, FF_RGB=5, FF_RGBA=6 };
enum FFStatus { FF_PASS=0, FF_FAIL=1, FF_UNKNOWN=2 };
enum FFReason {
    FF_BLACK=1, FF_WHITE=2, FF_FLAT=4, FF_BLUR=8, FF_DARK=16,
    FF_BRIGHT=32, FF_CONTRAST=64, FF_NOISE=128, FF_TONES=256, FF_FREEZE=512
};
enum FFMetric {
    FF_SCORE, FF_REASONS, FF_REPEATS, FF_SUSPECTED_FREEZE,
    FF_MEAN, FF_STD, FF_NEAR_BLACK, FF_NEAR_WHITE, FF_LEVELS, FF_CHANNEL_SPAN, FF_CHANNEL_STD,
    FF_LAP_VAR, FF_NATIVE_LAP_RMS, FF_DETAIL, FF_NOISE_SIGMA, FF_FRAME_MAD,
    FF_SHARPNESS, FF_BRIGHTNESS, FF_CONTRAST_PART, FF_CLEANLINESS, FF_TONE_PART,
    FF_BLOCK_RATIO, FF_BLOCK_EXCESS, FF_BLOCK_PERIOD, FF_BLOCK_EVIDENCE,
    FF_STRIPE_AMPLITUDE, FF_STRIPE_COHERENCE, FF_STRIPE_PERIODICITY, FF_STRIPE_PERIOD,
    FF_STRIPE_AXIS, FF_STRIPE_EVIDENCE, FF_FLICKER_AMPLITUDE, FF_FLICKER_ALTERNATION,
    FF_FLICKER_EVIDENCE, FF_BLOCK_STATUS, FF_STRIPE_STATUS, FF_FLICKER_STATUS,
    FF_METRIC_COUNT
};
typedef struct FFDetector FFDetector;
/* freeze_after=0 and temporal=0 disable those independent time checks.
   max_side: 8..1024. One handle per ordered stream. Not thread safe. */
FFDetector* ff_create(int max_side, int temporal, int freeze_after, double mad_threshold);
void ff_destroy(FFDetector* detector);
void ff_reset(FFDetector* detector);
int ff_result_size(void);
/* Optional profile thresholds are positive, finite; 0 <= margin < 1.
   Setting them does not reset temporal state. */
int ff_set_thresholds(FFDetector* detector, double block, double stripe, double flicker, double margin);
/* detector_index: 0 blockiness, 1 stripes, 2 flicker.
   One or two artifact metric indices and positive thresholds. Disabled returns UNKNOWN. */
int ff_set_rule(FFDetector*,int detector_index,const int* metric_indices,const double* thresholds,
                int term_count,double margin,int enabled);
/* byte_count is checked against width/height/stride. Input alpha is ignored.
   Unknown measurements are NaN; statuses are FFStatus. stripe axis 0=vertical,
   1=horizontal. Returns 0 success, -1 invalid arguments, -2 internal failure.
   out must have at least FF_METRIC_COUNT doubles. */
int ff_analyze(FFDetector* detector, const uint8_t* pixels, size_t byte_count,
               int width, int height, size_t row_stride, int format,
               double* out, size_t out_count);
#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
extern "C" {
#endif
enum FFReferenceMetric { FF_REF_MAE, FF_REF_PEAK, FF_REF_CHANGED16, FF_REF_MAX_TILE_MAE, FF_REF_COUNT };
/* Registered, explicitly known-good reference, same format and dimensions.
   Alpha is ignored. Compare full pixels, not subsampled metrics.
   Changed16 is fraction of pixels with a channel difference >=16. */
int ff_compare_frames(const uint8_t* candidate,size_t candidate_count,size_t candidate_stride,
                      const uint8_t* reference,size_t reference_count,size_t reference_stride,
                      int width,int height,int format,double* out,size_t out_count);
#ifdef __cplusplus
}
#endif

package io.fastframe.iqa;

import java.nio.ByteBuffer;

/** CPU-only detector. One instance per ordered source; close when done. */
public final class NativeDetector implements AutoCloseable {
    public static final int GRAY=1, BGR=3, BGRA=4, RGB=5, RGBA=6;
    public static final int PASS=0, FAIL=1, UNKNOWN=2;
    public static final int BLACK=1, WHITE=2, FLAT=4, BLUR=8, DARK=16, BRIGHT=32,
            CONTRAST=64, NOISE=128, TONES=256, FREEZE=512;

    public static final int SCORE=0, REASONS=1, REPEATS=2, SUSPECTED_FREEZE=3,
            MEAN=4, STD=5, NEAR_BLACK=6, NEAR_WHITE=7, LEVELS=8, CHANNEL_SPAN=9,
            CHANNEL_STD=10, LAP_VAR=11, NATIVE_LAP_RMS=12, DETAIL=13, NOISE_SIGMA=14,
            FRAME_MAD=15, SHARPNESS=16, BRIGHTNESS=17, CONTRAST_PART=18, CLEANLINESS=19,
            TONE_PART=20, BLOCK_RATIO=21, BLOCK_EXCESS=22, BLOCK_PERIOD=23, BLOCK_EVIDENCE=24,
            STRIPE_AMPLITUDE=25, STRIPE_COHERENCE=26, STRIPE_PERIODICITY=27, STRIPE_PERIOD=28,
            STRIPE_AXIS=29, STRIPE_EVIDENCE=30, FLICKER_AMPLITUDE=31, FLICKER_ALTERNATION=32,
            FLICKER_EVIDENCE=33, BLOCK_STATUS=34, STRIPE_STATUS=35, FLICKER_STATUS=36, METRIC_COUNT=37;

    private static boolean loaded;
    private long handle;
    private static synchronized void load(String absoluteLibrary) {
        if (loaded) return;
        if (absoluteLibrary == null) System.loadLibrary("fastframe_detector");
        else System.load(absoluteLibrary);
        loaded = true;
    }

    /** App build loads libfastframe_detector.so from its packaged native libraries. */
    public NativeDetector(boolean temporal, int freezeAfter) {
        this(null, 320, temporal, freezeAfter, 1.5);
    }

    /** Explicit absolute path is intended for local trusted test builds. */
    public NativeDetector(String absoluteLibrary, int maxSide, boolean temporal,
                          int freezeAfter, double madThreshold) {
        load(absoluteLibrary);
        handle = create(maxSide, temporal, freezeAfter, madThreshold);
        if (handle == 0) throw new IllegalArgumentException("invalid detector options");
    }

    public synchronized Result analyze(ByteBuffer frame, int width, int height, int rowStride, int format) {
        ensureOpen();
        if (frame == null || !frame.isDirect()) throw new IllegalArgumentException("direct ByteBuffer required");
        // Position and limit are honored; JNI sees the remaining bytes.
        return new Result(analyzeNative(handle, frame.slice(), width, height, rowStride, format));
    }

    /** Compare explicitly known-good and registered frames. Does not alter detector state. */
    public synchronized ReferenceResult compareReference(ByteBuffer candidate, ByteBuffer reference,
                                                          int width,int height,int candidateStride,int referenceStride,int format) {
        ensureOpen();
        if (candidate==null || reference==null || !candidate.isDirect() || !reference.isDirect())
            throw new IllegalArgumentException("direct ByteBuffers required");
        return new ReferenceResult(compareNative(candidate.slice(),reference.slice(),width,height,
                                                  candidateStride,referenceStride,format));
    }
    public static final class ReferenceResult {
        public final double mae,peak,changed16,maxTileMae;
        ReferenceResult(double[] v){mae=v[0];peak=v[1];changed16=v[2];maxTileMae=v[3];}
        public boolean exactMatch(){return peak==0;}
        public boolean within(double maxMae,double maxPeak,double maxChanged16,double maxTile){
            if (!Double.isFinite(maxMae)||!Double.isFinite(maxPeak)||!Double.isFinite(maxChanged16)||
                !Double.isFinite(maxTile)||maxMae<0||maxPeak<0||maxChanged16<0||maxChanged16>1||maxTile<0)
                throw new IllegalArgumentException("invalid reference tolerance");
            return mae<=maxMae&&peak<=maxPeak&&changed16<=maxChanged16&&maxTileMae<=maxTile;
        }
    }
    public synchronized void reset() { ensureOpen(); resetNative(handle); }
    public synchronized void setThresholds(double block, double stripe, double flicker, double margin) {
        ensureOpen();
        if (thresholds(handle, block, stripe, flicker, margin) != 0)
            throw new IllegalArgumentException("invalid thresholds");
    }
    /** detectorIndex: 0 blockiness, 1 stripes, 2 flicker; 1 or 2 metric indexes. */
    public synchronized void setRule(int detectorIndex,int[] metricIndexes,double[] thresholds,
                                     double margin,boolean enabled) {
        ensureOpen();
        if(ruleNative(handle,detectorIndex,metricIndexes,thresholds,margin,enabled)!=0)
            throw new IllegalArgumentException("unsupported rule or threshold");
    }
    private void ensureOpen() {
        if (handle == 0) throw new IllegalStateException("detector closed");
    }
    @Override public synchronized void close() {
        if (handle != 0) { destroy(handle); handle=0; }
    }

    public static final class Result {
        private final double[] fields;
        Result(double[] values) {
            if (values == null || values.length != METRIC_COUNT) throw new IllegalStateException("invalid native result");
            this.fields=values;
        }
        public double get(int index) { return fields[index]; }
        public double score() { return fields[SCORE]; }
        public int reasons() { return (int)fields[REASONS]; }
        public int blockiness() { return (int)fields[BLOCK_STATUS]; }
        public int stripes() { return (int)fields[STRIPE_STATUS]; }
        public int flicker() { return (int)fields[FLICKER_STATUS]; }
        public boolean suspectedFreeze() { return fields[SUSPECTED_FREEZE] != 0; }
        public double[] values() { return fields.clone(); }
    }

    private static native long create(int maxSide, boolean temporal, int freezeAfter, double madThreshold);
    private static native void destroy(long handle);
    private static native void resetNative(long handle);
    private static native int thresholds(long handle, double block, double stripe, double flicker, double margin);
    private static native int ruleNative(long handle,int detector,int[] indexes,double[] limits,double margin,boolean enabled);
    private static native double[] compareNative(ByteBuffer a,ByteBuffer b,int w,int h,int as,int bs,int format);
    private static native double[] analyzeNative(long handle, ByteBuffer frame, int w, int h, int stride, int format);
}

#include "detector.h"
#include <jni.h>
#include <cstdint>
namespace {
FFDetector* handle(jlong value){return reinterpret_cast<FFDetector*>(static_cast<intptr_t>(value));}
void error(JNIEnv* env,const char* name,const char* message){
    jclass type=env->FindClass(name);if(type)env->ThrowNew(type,message);
}
}
extern "C" JNIEXPORT jlong JNICALL
Java_io_fastframe_iqa_NativeDetector_create(JNIEnv*,jclass,jint side,jboolean temporal,jint freeze,jdouble mad){
    return static_cast<jlong>(reinterpret_cast<intptr_t>(ff_create(side,temporal?1:0,freeze,mad)));
}
extern "C" JNIEXPORT void JNICALL
Java_io_fastframe_iqa_NativeDetector_destroy(JNIEnv*,jclass,jlong p){ff_destroy(handle(p));}
extern "C" JNIEXPORT void JNICALL
Java_io_fastframe_iqa_NativeDetector_resetNative(JNIEnv*,jclass,jlong p){ff_reset(handle(p));}
extern "C" JNIEXPORT jint JNICALL
Java_io_fastframe_iqa_NativeDetector_thresholds(JNIEnv*,jclass,jlong p,jdouble b,jdouble s,jdouble f,jdouble m){
    return ff_set_thresholds(handle(p),b,s,f,m);
}
extern "C" JNIEXPORT jdoubleArray JNICALL
Java_io_fastframe_iqa_NativeDetector_analyzeNative(JNIEnv* env,jclass,jlong p,jobject buffer,
                                                   jint w,jint h,jint stride,jint format){
    jlong capacity=env->GetDirectBufferCapacity(buffer);
    void* address=env->GetDirectBufferAddress(buffer);
    if(!address||capacity<0||stride<=0){
        error(env,"java/lang/IllegalArgumentException","direct ByteBuffer and positive stride required");return nullptr;
    }
    double out[FF_METRIC_COUNT];
    int rc=ff_analyze(handle(p),static_cast<const uint8_t*>(address),static_cast<size_t>(capacity),
                      w,h,static_cast<size_t>(stride),format,out,FF_METRIC_COUNT);
    if(rc){
        error(env,rc==-1?"java/lang/IllegalArgumentException":"java/lang/IllegalStateException","native detector rejected frame");
        return nullptr;
    }
    auto result=env->NewDoubleArray(FF_METRIC_COUNT);
    if(result)env->SetDoubleArrayRegion(result,0,FF_METRIC_COUNT,out);
    return result;
}
extern "C" JNIEXPORT jdoubleArray JNICALL
Java_io_fastframe_iqa_NativeDetector_compareNative(JNIEnv* env,jclass,jobject a,jobject b,
                                                   jint w,jint h,jint as,jint bs,jint format){
    void* ap=env->GetDirectBufferAddress(a);void* bp=env->GetDirectBufferAddress(b);
    jlong ac=env->GetDirectBufferCapacity(a),bc=env->GetDirectBufferCapacity(b);
    double out[FF_REF_COUNT];
    if(!ap||!bp||ac<0||bc<0||as<=0||bs<=0||
       ff_compare_frames(static_cast<const uint8_t*>(ap),ac,as,static_cast<const uint8_t*>(bp),bc,bs,
                         w,h,format,out,FF_REF_COUNT)){
        error(env,"java/lang/IllegalArgumentException","reference/candidate buffers must be registered and valid");return nullptr;
    }
    auto result=env->NewDoubleArray(FF_REF_COUNT);
    if(result)env->SetDoubleArrayRegion(result,0,FF_REF_COUNT,out);
    return result;
}
extern "C" JNIEXPORT jint JNICALL
Java_io_fastframe_iqa_NativeDetector_ruleNative(JNIEnv* env,jclass,jlong p,jint detector,
                                                jintArray ids,jdoubleArray limits,jdouble margin,jboolean enabled){
    if(!ids||!limits)return -1;
    jsize n=env->GetArrayLength(ids);
    if(n<1||n>2||n!=env->GetArrayLength(limits))return -1;
    jint indexes[2];jdouble thresholds[2];
    env->GetIntArrayRegion(ids,0,n,indexes);env->GetDoubleArrayRegion(limits,0,n,thresholds);
    if(env->ExceptionCheck())return -1;
    int ii[2];for(int i=0;i<n;++i)ii[i]=indexes[i];
    return ff_set_rule(handle(p),detector,ii,thresholds,n,margin,enabled?1:0);
}

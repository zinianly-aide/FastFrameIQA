#include "detector.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <vector>

extern "C" int ff_profiles(const uint8_t*, int, int, int32_t*, int32_t*);
namespace {
using Bytes = std::vector<uint8_t>;
using Vec = std::vector<double>;
using Complex = std::complex<double>;
constexpr double PI=3.14159265358979323846;
double nanv(){return std::numeric_limits<double>::quiet_NaN();}
double square(double x){return x*x;}
double ramp(double x,double lo,double hi){return std::clamp((x-lo)/(hi-lo),0.,1.);}
int channels(int fmt){return fmt==FF_GRAY?1:fmt==FF_BGR||fmt==FF_RGB?3:fmt==FF_BGRA||fmt==FF_RGBA?4:0;}
bool rgb(int fmt){return fmt==FF_RGB||fmt==FF_RGBA;}
uint8_t gray(const uint8_t* p,int c,bool is_rgb){
    if(c==1) return *p;
    int r=p[is_rgb?0:2],g=p[1],b=p[is_rgb?2:0];
    return static_cast<uint8_t>((9798*r+19235*g+3735*b+16384)>>15);
}
struct Image {
    const uint8_t* p; int w,h,c; size_t stride; bool is_rgb;
    const uint8_t* at(int y,int x) const {return p+size_t(y)*stride+size_t(x)*c;}
    uint8_t g(int y,int x) const {return gray(at(y,x),c,is_rgb);}
};
template<class T> double median(std::vector<T> v){
    if(v.empty()) return nanv();
    size_t m=v.size()/2;
    std::nth_element(v.begin(),v.begin()+m,v.end());
    double z=v[m];
    return v.size()%2?z:(z+*std::max_element(v.begin(),v.begin()+m))*.5;
}
std::vector<int> axis(int n,int max_count=64){
    int k=std::min(n,max_count);
    std::vector<int> v(k);
    for(int i=0;i<k;++i) v[i]=int((i+.5)*n/k);
    return v;
}
std::vector<int> patch_axis(int n){
    int w=std::min(32,n/2*2), k=std::min(5,n/w);
    std::vector<int> v;
    for(int i=0;i<k;++i){
        int s=int((i+.5)*n/k-w/2.);
        for(int j=0;j<w;++j)v.push_back(s+j);
    }
    return v;
}
int reflect(int i,int n){
    while(i<0||i>=n){i=i<0?-i:2*n-i-2;}
    return i;
}
struct Span {int start,end; double left,right;};
std::vector<Span> spans(int n,int m){
    std::vector<Span> v;
    double scale=double(n)/m;
    for(int i=0;i<m;++i){
        double lo=i*scale,hi=(i+1)*scale;
        int a=std::min(n-1,int(std::floor(lo))),b=std::min(n-1,int(std::ceil(hi))-1);
        v.push_back({a,b,a==b?hi-lo:1+std::floor(lo)-lo,a==b?hi-lo:hi-b});
    }
    return v;
}
double weight(const Span&s,int x){return x==s.start?s.left:x==s.end?s.right:1.;}
uint8_t byte(double x){return static_cast<uint8_t>(std::clamp(std::nearbyint(x),0.,255.));}

// Area downsampling, preserving all input pixels. Integer scale path is
// common for 720/1080/4K -> 320x180. Alpha is skipped.
Bytes thumbnail(const Image& in,int w,int h,int c){
    Bytes b(size_t(w)*h*c);
    if(w==in.w&&h==in.h){
        for(int y=0;y<h;++y) for(int x=0;x<w;++x)
            for(int k=0;k<c;++k)b[(size_t(y)*w+x)*c+k]=in.at(y,x)[k];
        return b;
    }
    if(in.w%w==0&&in.h%h==0){
        int dx=in.w/w,dy=in.h/h;double n=1./(double(dx)*dy);
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            uint64_t s[3]={};
            for(int yy=0;yy<dy;++yy){
                auto p=in.at(y*dy+yy,x*dx);
                if(c==1) for(int xx=0;xx<dx;++xx)s[0]+=p[xx];
                else for(int xx=0;xx<dx;++xx,p+=in.c){s[0]+=p[0];s[1]+=p[1];s[2]+=p[2];}
            }
            for(int k=0;k<c;++k)b[(size_t(y)*w+x)*c+k]=byte(s[k]*n);
        }
        return b;
    }
    // Fractional area computed with separable boundary weights. No padded
    // source pixels, so unusual aspect ratios and odd sizes are supported.
    auto xs=spans(in.w,w),ys=spans(in.h,h);
    double n=double(w)*h/(double(in.w)*in.h);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        double s[3]={};
        auto a=xs[x],bb=ys[y];
        for(int yy=bb.start;yy<=bb.end;++yy){
            double sy[3]={};
            auto p=in.at(yy,a.start);
            for(int xx=a.start;xx<=a.end;++xx,p+=in.c){
                double f=weight(a,xx);
                for(int k=0;k<c;++k)sy[k]+=f*p[k];
            }
            double f=weight(bb,yy);
            for(int k=0;k<c;++k)s[k]+=f*sy[k];
        }
        for(int k=0;k<c;++k)b[(size_t(y)*w+x)*c+k]=byte(s[k]*n);
    }
    return b;
}
Bytes to_gray(const Bytes& in,int c,bool is_rgb){
    if(c==1)return in;
    Bytes out(in.size()/c);
    for(size_t i=0;i<out.size();++i)out[i]=gray(in.data()+i*c,c,is_rgb);
    return out;
}
int histogram_median(const std::array<int,511>& h,int rank){
    int n=0;
    for(int i=0;i<511;++i){n+=h[i];if(n>=rank)return i;}
    return 510;
}
int haar(const Bytes& g,int w,int y,int x){
    size_t i=size_t(y)*w+x;
    return std::abs(int(g[i])-g[i+1]-g[i+w]+g[i+w+1]);
}
double sigma(const Bytes& g,int w,int h,bool tiled){
    if(tiled&&std::min(w,h)>=64){
        std::vector<int> med;
        for(int y=0;y<h;y+=32)for(int x=0;x<w;x+=32){
            std::array<int,511> bins{};
            for(int yy=y;yy<y+32;yy+=2)for(int xx=x;xx<x+32;xx+=2)++bins[haar(g,w,yy,xx)];
            med.push_back(histogram_median(bins,128));
        }
        auto q=med.begin()+med.size()/4;
        std::nth_element(med.begin(),q,med.end());
        return *q/1.349;
    }
    std::array<int,511> bins{}; int count=0;
    for(int y=0;y+1<h;y+=2)for(int x=0;x+1<w;x+=2){++bins[haar(g,w,y,x)];++count;}
    return count?histogram_median(bins,(count+1)/2)/1.349:0.;
}
int lap(const Bytes& g,int w,int h,int y,int x){
    return int(g[size_t(reflect(y-1,h))*w+x])+g[size_t(reflect(y+1,h))*w+x]+
        g[size_t(y)*w+reflect(x-1,w)]+g[size_t(y)*w+reflect(x+1,w)]-4*g[size_t(y)*w+x];
}
double lap_energy(const Bytes& g,int w,int h,bool patches,bool variance){
    double s=0,ss=0;int count=0;
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        if(patches&&std::min(w,h)>=32&&(y%32==0||y%32==31||x%32==0||x%32==31))continue;
        int z=lap(g,w,h,y,x);s+=z;ss+=z*z;++count;
    }
    return count?std::max(0.,ss/count-(variance?square(s/count):0.)):0.;
}
struct SpectrumPlan {
    int n=0,m=0;
    std::vector<int> rev;
    std::vector<Complex> root,chirp,kernel,work;
    Vec hann;
    void fft(std::vector<Complex>& a,bool inverse) const{
        for(int i=0;i<m;++i)if(i<rev[i])std::swap(a[i],a[rev[i]]);
        for(int k=2;k<=m;k*=2){
            int half=k/2,step=m/k;
            for(int i=0;i<m;i+=k)for(int j=0;j<half;++j){
                auto r=root[j*step];if(inverse)r=std::conj(r);
                auto u=a[i+j],v=a[i+j+half]*r;
                a[i+j]=u+v;a[i+j+half]=u-v;
            }
        }
        if(inverse)for(auto& z:a)z/=m;
    }
    void init(int count){
        if(n==count)return;
        n=count;m=1;while(m<2*n-1)m*=2;
        rev.resize(m);rev[0]=0;
        for(int i=1;i<m;++i)rev[i]=(rev[i/2]/2)+((i&1)?m/2:0);
        root.resize(m/2);
        for(int i=0;i<m/2;++i)root[i]=std::polar(1.,-2*PI*i/m);
        chirp.resize(n);hann.resize(n);kernel.assign(m,{});work.resize(m);
        for(int i=0;i<n;++i){
            double phase=PI*(int64_t(i)*i%(2*n))/n;
            chirp[i]=std::polar(1.,-phase);
            hann[i]=.5-.5*std::cos(2*PI*i/(n-1));
            kernel[i]=std::conj(chirp[i]);if(i)kernel[m-i]=kernel[i];
        }
        fft(kernel,false);
    }
    Vec power(const Vec& x){
        init(int(x.size()));
        std::fill(work.begin(),work.end(),Complex{});
        double mean=std::accumulate(x.begin(),x.end(),0.)/n;
        for(int i=0;i<n;++i)work[i]=chirp[i]*((x[i]-mean)*hann[i]);
        fft(work,false);
        for(int i=0;i<m;++i)work[i]*=kernel[i];
        fft(work,true);
        Vec out(n/2+1);
        // Unit magnitude chirp leaves power unchanged.
        for(size_t i=0;i<out.size();++i)out[i]=std::norm(work[i]);
        return out;
    }
};
struct Profile {Vec abs,sign;};
Profile profiles(const Bytes& samples,int rows,int cols){
    std::vector<int32_t> a(cols-1),s(cols-1);
    ff_profiles(samples.data(),rows,cols,a.data(),s.data());
    Profile p{Vec(cols-1),Vec(cols-1)};
    for(int i=0;i<cols-1;++i){p.abs[i]=double(a[i])/rows;p.sign[i]=double(s[i])/rows;}
    return p;
}
struct Block {double ratio=nanv(),excess=nanv(),period=nanv();};
Block block(const Vec& a,int period){
    if(int(a.size())<period*4)return {};
    Vec phase(period),count(period);
    for(size_t i=0;i<a.size();++i){phase[i%period]+=a[i];++count[i%period];}
    for(int i=0;i<period;++i)phase[i]/=count[i];
    double med=median(phase),excess=std::max(0.,*std::max_element(phase.begin(),phase.end())-med);
    return {excess/(med+1),excess,double(period)};
}
struct Stripe {double amp=nanv(),coh=nanv(),energy=nanv(),period=nanv();};
Stripe stripe(const Profile& p,SpectrumPlan& plan){
    int n=int(p.sign.size());if(n<64)return {};
    Vec a(n);for(int i=0;i<n;++i)a[i]=std::abs(p.sign[i]);
    double coh=std::accumulate(a.begin(),a.end(),0.)/(std::accumulate(p.abs.begin(),p.abs.end(),0.)+1e-9);
    double q=.9*(n-1);int floorq=int(q);
    std::nth_element(a.begin(),a.begin()+floorq,a.end());
    double amp=a[floorq]+(q-floorq)*(*std::min_element(a.begin()+floorq+1,a.end())-a[floorq]);
    auto power=plan.power(p.sign);
    int lo=std::max(2,(n+63)/64),hi=std::min(int(power.size())-1,n/4);
    if(lo>hi)return {};
    int peak=int(std::max_element(power.begin()+lo,power.begin()+hi+1)-power.begin());
    double e=power[peak-1]+power[peak]+(peak+1<int(power.size())?power[peak+1]:0);
    return {amp,coh,std::min(1.,e/(std::accumulate(power.begin()+1,power.end(),0.)+1e-9)),double(n)/peak};
}
struct ArtifactRule {
    int index[2]={}; double threshold[2]={}; int count=1;
    double margin=.1; bool enabled=true;
    int status(const double* values)const{
        if(!enabled)return FF_UNKNOWN;
        double score=std::numeric_limits<double>::infinity();
        for(int i=0;i<count;++i){
            double v=values[index[i]];
            if(!std::isfinite(v))return FF_UNKNOWN;
            score=std::min(score,v/threshold[i]);
        }
        return score>=1?FF_FAIL:score>=1-margin?FF_UNKNOWN:FF_PASS;
    }
};
bool valid_feature(int idx){return (idx>=FF_BLOCK_RATIO&&idx<=FF_FLICKER_EVIDENCE)&&idx!=FF_STRIPE_AXIS;}
} // namespace

struct FFDetector {
    int max_side,freeze_after;bool temporal;double mad_threshold;
    int width=0,height=0,format=0,repeats=0;
    ArtifactRule rules[3]={
        {{FF_BLOCK_EXCESS,0},{2.820376341036445,0},1,.1,true},
        {{FF_STRIPE_EVIDENCE,0},{1.6592646138671927,0},1,.1,true},
        {{FF_FLICKER_EVIDENCE,0},{9.38083151964686,0},1,.1,true}
    };
    Bytes anchor,previous;
    std::deque<double> history;
    std::vector<int> xs,ys,px,py;
    SpectrumPlan xplan,yplan;
    FFDetector(int side,bool temp,int freeze,double mad):max_side(side),freeze_after(freeze),temporal(temp),mad_threshold(mad){}
    void reset(){
        width=height=format=repeats=0;anchor.clear();previous.clear();history.clear();
        xs.clear();ys.clear();px.clear();py.clear();
    }
    void prepare(int w,int h,int fmt){
        if(w==width&&h==height&&fmt==format)return;
        reset();width=w;height=h;format=fmt;
        xs=axis(w);ys=axis(h);px=patch_axis(w);py=patch_axis(h);
    }
    void artifacts(const Image& in,double* r){
        Bytes rows(size_t(ys.size())*in.w),cols(size_t(xs.size())*in.h);
        for(size_t i=0;i<ys.size();++i)for(int x=0;x<in.w;++x)
            rows[i*in.w+x]=in.g(ys[i],x);
        for(int y=0;y<in.h;++y)for(size_t i=0;i<xs.size();++i)
            cols[i*in.h+y]=in.g(y,xs[i]);
        Profile x=profiles(rows,int(ys.size()),in.w),y=profiles(cols,int(xs.size()),in.h);
        Block chosen;
        for(int period:{8,16}){
            Block a=block(x.abs,period),b=block(y.abs,period);
            if(!std::isfinite(a.ratio)||!std::isfinite(b.ratio))continue;
            Block z{std::min(a.ratio,b.ratio),std::min(a.excess,b.excess),double(period)};
            if(!std::isfinite(chosen.ratio)||z.ratio*z.excess>chosen.ratio*chosen.excess)chosen=z;
        }
        r[FF_BLOCK_RATIO]=chosen.ratio;r[FF_BLOCK_EXCESS]=chosen.excess;
        r[FF_BLOCK_PERIOD]=chosen.period;r[FF_BLOCK_EVIDENCE]=chosen.ratio*chosen.excess;
        Stripe a=stripe(x,xplan),b=stripe(y,yplan);
        int orientation=0;
        if(!std::isfinite(a.amp)||(std::isfinite(b.amp)&&b.amp*b.coh*b.energy>a.amp*a.coh*a.energy)){
            a=b;orientation=1;
        }
        r[FF_STRIPE_AMPLITUDE]=a.amp;r[FF_STRIPE_COHERENCE]=a.coh;
        r[FF_STRIPE_PERIODICITY]=a.energy;r[FF_STRIPE_PERIOD]=a.period;
        r[FF_STRIPE_AXIS]=std::isfinite(a.amp)?double(orientation):nanv();
        r[FF_STRIPE_EVIDENCE]=a.amp*a.coh*a.energy;
        if(temporal){
            Bytes sample;sample.reserve(ys.size()*xs.size());
            // These points are already present in the row scanlines.
            for(size_t i=0;i<ys.size();++i)for(int xcoord:xs)sample.push_back(rows[i*in.w+xcoord]);
            if(!previous.empty()){
                Vec d(sample.size());
                for(size_t i=0;i<d.size();++i)d[i]=int(sample[i])-previous[i];
                double shift=median(d);
                for(double& z:d)z=std::abs(z-shift);
                int count=int(std::count_if(d.begin(),d.end(),[](double z){return z<=5;}));
                if(median(d)>3||double(count)/d.size()<.75)history.clear();
                else{if(history.size()==8)history.pop_front();history.push_back(shift);}
            }
            previous=std::move(sample);
            if(history.size()==8){
                Vec amplitudes;int alternations=0;
                for(size_t i=0;i<history.size();++i){
                    amplitudes.push_back(std::abs(history[i]));
                    if(i&&history[i]*history[i-1]<0)++alternations;
                }
                r[FF_FLICKER_AMPLITUDE]=median(amplitudes);
                r[FF_FLICKER_ALTERNATION]=alternations/7.;
                r[FF_FLICKER_EVIDENCE]=r[FF_FLICKER_AMPLITUDE]*r[FF_FLICKER_ALTERNATION];
            }
        }
        for(int i=0;i<3;++i)r[FF_BLOCK_STATUS+i]=rules[i].status(r);
    }
    void quality(const Image& in,double* r){
        double scale=std::min(1.,double(max_side)/std::max(in.w,in.h));
        int w=std::max(2,int(std::nearbyint(in.w*scale))),h=std::max(2,int(std::nearbyint(in.h*scale)));
        int c=in.c==1?1:3; int n=w*h;
        Bytes small=thumbnail(in,w,h,c),g=to_gray(small,c,in.is_rgb);
        std::array<int,256> hist{};double sum=0,ss=0;
        for(uint8_t z:g){++hist[z];sum+=z;ss+=z*z;}
        double mean=sum/n,stddev=std::sqrt(std::max(0.,ss/n-square(mean)));
        int near_black=0,near_white=0,levels=0;
        for(int i=0;i<256;++i){
            if(i<=8)near_black+=hist[i];
            if(i>=247)near_white+=hist[i];
            if(hist[i]>=std::max(1.,n*.0002))++levels;
        }
        double channel_mean[3]={},channel_ss[3]={};
        for(int i=0;i<n;++i)for(int k=0;k<c;++k){
            int z=small[size_t(i)*c+k];channel_mean[k]+=z;channel_ss[k]+=z*z;
        }
        double max_std=0;
        for(int k=0;k<c;++k){
            channel_mean[k]/=n;
            max_std=std::max(max_std,std::sqrt(std::max(0.,channel_ss[k]/n-square(channel_mean[k]))));
        }
        double span=*std::max_element(channel_mean,channel_mean+c)-*std::min_element(channel_mean,channel_mean+c);
        Bytes native;native.reserve(px.size()*py.size());
        for(int y:py)for(int x:px)native.push_back(in.g(y,x));
        double noise=sigma(native,int(px.size()),int(py.size()),true);
        double native_rms=std::sqrt(lap_energy(native,int(px.size()),int(py.size()),true,false));
        double lap_var=lap_energy(g,w,h,false,true), thumb_noise=sigma(g,w,h,false);
        double detail=std::max(.08*lap_var,lap_var-20*square(thumb_noise));
        r[FF_MEAN]=mean;r[FF_STD]=stddev;r[FF_NEAR_BLACK]=double(near_black)/n;r[FF_NEAR_WHITE]=double(near_white)/n;
        r[FF_LEVELS]=levels;r[FF_CHANNEL_SPAN]=span;r[FF_CHANNEL_STD]=max_std;
        r[FF_LAP_VAR]=lap_var;r[FF_NATIVE_LAP_RMS]=native_rms;r[FF_DETAIL]=detail;r[FF_NOISE_SIGMA]=noise;
        double sharp=ramp(std::log1p(detail),std::log1p(3.),std::log1p(160.));
        if(native_rms>.45)sharp=std::min(sharp,ramp(native_rms,1.9,7));
        double bright=ramp(mean,12,62)*(1-ramp(mean,208,248));
        double contrast=ramp(stddev,6,40),clean=1-ramp(noise,4,12),tones=ramp(levels,8,100);
        r[FF_SHARPNESS]=sharp;r[FF_BRIGHTNESS]=bright;r[FF_CONTRAST_PART]=contrast;
        r[FF_CLEANLINESS]=clean;r[FF_TONE_PART]=tones;
        int reasons=0;
        double score=0;
        if(span<12&&r[FF_NEAR_BLACK]>=.995)reasons=FF_BLACK;
        else if(span<12&&r[FF_NEAR_WHITE]>=.995)reasons=FF_WHITE;
        else if(max_std<1.5&&noise<3){score=5;reasons=FF_FLAT;}
        else{
            if(sharp<.68)reasons|=FF_BLUR;
            if(bright<.75)reasons|=mean<128?FF_DARK:FF_BRIGHT;
            if(contrast<.75)reasons|=FF_CONTRAST;
            if(clean<.6)reasons|=FF_NOISE;
            if(tones<.55)reasons|=FF_TONES;
            double weighted=0;
            const double parts[]={sharp,bright,contrast,clean,tones};
            const double weights[]={3,1.5,2,3,1};
            for(int i=0;i<5;++i)weighted+=weights[i]*std::log((parts[i]+.03)/1.03);
            score=100*std::exp(weighted/10.5);
        }
        if(freeze_after>0){
            if(!anchor.empty()){
                int peak=0;double sums[3]={};
                Bytes delta(small.size());
                for(size_t i=0;i<small.size();++i){
                    int d=std::abs(int(small[i])-anchor[i]);delta[i]=d;
                    peak=std::max(peak,d);sums[i%c]+=d;
                }
                double mad=*std::max_element(sums,sums+c)/n;r[FF_FRAME_MAD]=mad;
                bool same=mad<=mad_threshold;
                if(same&&mad>0&&peak>12){
                    same=peak<=48;
                    // cv2.blur on uint8 rounds the local 5x5 average.
                    for(int y=0;same&&y<h;++y)for(int x=0;same&&x<w;++x)for(int k=0;k<c;++k){
                        int sum_box=0;
                        for(int yy=-2;yy<=2;++yy)for(int xx=-2;xx<=2;++xx)
                            sum_box+=delta[(size_t(reflect(y+yy,h))*w+reflect(x+xx,w))*c+k];
                        if(std::nearbyint(sum_box/25.)>15){same=false;break;}
                    }
                }
                repeats=same?(repeats<std::numeric_limits<int>::max()?repeats+1:repeats):0;
            }
            if(!repeats)anchor=std::move(small);
        }
        bool freeze=freeze_after>0&&repeats>=freeze_after;
        if(freeze){reasons|=FF_FREEZE;score=std::min(20.,score);}
        r[FF_REPEATS]=repeats;r[FF_SUSPECTED_FREEZE]=freeze;
        r[FF_REASONS]=reasons;r[FF_SCORE]=std::nearbyint(score*10)/10.;
    }
};

extern "C" FFDetector* ff_create(int side,int temporal,int freeze,double mad){
    if(side<8||side>1024||(temporal!=0&&temporal!=1)||freeze<0||!std::isfinite(mad)||mad<0||mad>255)return nullptr;
    try{return new FFDetector(side,temporal!=0,freeze,mad);}catch(...){return nullptr;}
}
extern "C" void ff_destroy(FFDetector* d){delete d;}
extern "C" void ff_reset(FFDetector* d){if(d)d->reset();}
extern "C" int ff_result_size(void){return FF_METRIC_COUNT;}
extern "C" int ff_set_thresholds(FFDetector*d,double b,double s,double f,double m){
    if(!d||!std::isfinite(b)||!std::isfinite(s)||!std::isfinite(f)||!std::isfinite(m)||b<=0||s<=0||f<=0||m<0||m>=1)return -1;
    const int ids[]={FF_BLOCK_EXCESS,FF_STRIPE_EVIDENCE,FF_FLICKER_EVIDENCE};
    const double values[]={b,s,f};
    for(int i=0;i<3;++i)d->rules[i]={{ids[i],0},{values[i],0},1,m,true};
    return 0;
}
extern "C" int ff_set_rule(FFDetector*d,int det,const int* indexes,const double* thresholds,
                            int count,double margin,int enabled){
    if(!d||det<0||det>2||!indexes||!thresholds||count<1||count>2||
        !std::isfinite(margin)||margin<0||margin>=1||(enabled!=0&&enabled!=1))return -1;
    for(int i=0;i<count;++i)if(!valid_feature(indexes[i])||!std::isfinite(thresholds[i])||thresholds[i]<=0)return -1;
    ArtifactRule rule;rule.count=count;rule.margin=margin;rule.enabled=enabled!=0;
    for(int i=0;i<count;++i){rule.index[i]=indexes[i];rule.threshold[i]=thresholds[i];}
    d->rules[det]=rule;return 0;
}
extern "C" int ff_analyze(FFDetector*d,const uint8_t*p,size_t count,int w,int h,size_t stride,int fmt,double*out,size_t cap){
    int c=channels(fmt);
    if(!d||!p||!out||cap<FF_METRIC_COUNT||w<8||h<8||w>16384||h>16384||!c)return -1;
    size_t line=size_t(w)*c;
    if(stride<line||count<line||stride>(count-line)/size_t(h-1))return -1;
    try{
        std::fill(out,out+FF_METRIC_COUNT,nanv());
        d->prepare(w,h,fmt);
        Image im{p,w,h,c,stride,rgb(fmt)};
        d->quality(im,out);d->artifacts(im,out);return 0;
    }catch(...){d->reset();return -2;}
}

extern "C" int ff_compare_frames(const uint8_t* a,size_t ac,size_t as,
                                  const uint8_t* b,size_t bc,size_t bs,
                                  int w,int h,int fmt,double*out,size_t cap){
    int c=channels(fmt),active=c==1?1:3;
    if(!a||!b||!out||cap<FF_REF_COUNT||w<8||h<8||w>16384||h>16384||!c)return -1;
    size_t line=size_t(w)*c;
    if(as<line||bs<line||ac<line||bc<line||as>(ac-line)/size_t(h-1)||bs>(bc-line)/size_t(h-1))return -1;
    uint64_t total=0,changed=0;int peak=0;double max_tile=0;
    for(int y0=0;y0<h;y0+=32)for(int x0=0;x0<w;x0+=32){
        int y1=std::min(y0+32,h),x1=std::min(x0+32,w);
        uint64_t sum=0;
        for(int y=y0;y<y1;++y){
            const uint8_t* p=a+size_t(y)*as+size_t(x0)*c;
            const uint8_t* q=b+size_t(y)*bs+size_t(x0)*c;
            for(int x=x0;x<x1;++x,p+=c,q+=c){
                int mx=0;
                for(int k=0;k<active;++k){
                    int d=std::abs(int(p[k])-q[k]);sum+=d;mx=std::max(mx,d);
                }
                peak=std::max(peak,mx);changed+=mx>=16;
            }
        }
        total+=sum;
        max_tile=std::max(max_tile,double(sum)/((y1-y0)*(x1-x0)*active));
    }
    out[FF_REF_MAE]=double(total)/(double(w)*h*active);out[FF_REF_PEAK]=peak;
    out[FF_REF_CHANGED16]=double(changed)/(double(w)*h);out[FF_REF_MAX_TILE_MAE]=max_tile;
    return 0;
}

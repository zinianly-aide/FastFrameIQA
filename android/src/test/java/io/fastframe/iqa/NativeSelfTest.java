package io.fastframe.iqa;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.FileInputStream;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Locale;

/** Run as a plain Java main via Android app_process. Synthetic data only. */
public final class NativeSelfTest {
    private static void require(boolean condition,String message) {
        if (!condition) throw new AssertionError(message);
    }

    private static void vectors(String library,String file) throws Exception {
        double maxDelta=0;
        try (DataInputStream in=new DataInputStream(new BufferedInputStream(new FileInputStream(file)));
             NativeDetector detector=new NativeDetector(library,320,true,3,1.5)) {
            require(in.readInt()==0x46465631,"vector format");
            int n=in.readInt();
            for(int i=0;i<n;i++){
                int reset=in.readInt(),w=in.readInt(),h=in.readInt(),format=in.readInt(),
                        stride=in.readInt(),size=in.readInt();
                double score=in.readDouble();
                int flags=in.readInt(),b=in.readInt(),s=in.readInt(),f=in.readInt(),
                        repeats=in.readInt(),freeze=in.readInt();
                byte[] pixels=new byte[size];in.readFully(pixels);
                // Exercise nonzero ByteBuffer offset and padded row strides.
                ByteBuffer direct=ByteBuffer.allocateDirect(size+3);
                direct.position(3);direct.put(pixels);direct.flip();direct.position(3);
                if(reset!=0)detector.reset();
                NativeDetector.Result r=detector.analyze(direct,w,h,stride,format);
                require(direct.position()==3,"input position changed");
                double delta=Math.abs(r.score()-score);maxDelta=Math.max(maxDelta,delta);
                require(delta<=1,"score mismatch "+i+": "+score+" != "+r.score());
                require(r.reasons()==flags,"reason mismatch "+i);
                require(r.blockiness()==b&&r.stripes()==s&&r.flicker()==f,"artifact mismatch "+i);
                require((int)r.get(NativeDetector.REPEATS)==repeats&&r.suspectedFreeze()==(freeze!=0),"sequence mismatch "+i);
            }
            require(in.read()==-1,"trailing data");
            require(n>0,"empty vector file");
            boolean rejected=false;
            try { detector.analyze(ByteBuffer.allocateDirect(12),320,180,320,NativeDetector.GRAY); }
            catch(IllegalArgumentException e){rejected=true;}
            require(rejected,"short buffer accepted");
            System.out.printf(Locale.US,"%d/%d Python-reference vectors passed; max score delta=%.3f; short buffer rejected%n",n,n,maxDelta);
        }
    }

    private static ByteBuffer image(int w,int h,int c,boolean reverse) {
        ByteBuffer b=ByteBuffer.allocateDirect(w*h*c);
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            int xx=reverse?w-1-x:x;
            int v=40+((xx*131/w+y*71/h+((xx/31+y/27)%2)*8)%175);
            b.put((byte)v);
            if(c==3){b.put((byte)Math.min(255,v+10));b.put((byte)Math.max(0,v-12));}
        }
        b.flip();
        return b;
    }

    private static void reference(String library){
        int w=384,h=256;
        ByteBuffer a=ByteBuffer.allocateDirect(w*h),b=ByteBuffer.allocateDirect(w*h);
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            byte z=(byte)(45+((x/8+y/8)%2)*150);
            a.put(z);b.put(z);
        }
        a.flip();b.flip();
        try(NativeDetector d=new NativeDetector(library,320,false,0,1.5)){
            require(d.analyze(a,w,h,w,NativeDetector.GRAY).blockiness()==NativeDetector.FAIL,"expected grid evidence");
            require(d.compareReference(a,b,w,h,w,w,NativeDetector.GRAY).exactMatch(),"exact reference");
            b.put(0,(byte)255);
            NativeDetector.ReferenceResult diff=d.compareReference(a,b,w,h,w,w,NativeDetector.GRAY);
            require(!diff.exactMatch()&&diff.peak>100&&diff.maxTileMae>0,"local reference delta");
            d.setRule(0,new int[]{NativeDetector.BLOCK_EXCESS},new double[]{1},.1,false);
            require(d.analyze(a,w,h,w,NativeDetector.GRAY).blockiness()==NativeDetector.UNKNOWN,"disabled config");
            d.setRule(0,new int[]{NativeDetector.BLOCK_EXCESS,NativeDetector.BLOCK_RATIO},new double[]{1,1},.1,true);
            require(d.analyze(a,w,h,w,NativeDetector.GRAY).blockiness()==NativeDetector.FAIL,"conjunction config");
            System.out.println("Reference and custom rule JNI checks passed");
        }
    }

    private static void benchmark(String library) {
        int[][] sizes={{320,180},{1280,720},{1920,1080},{3840,2160}};
        for(int[] wh:sizes)for(int c:new int[]{1,3}){
            int w=wh[0],h=wh[1],count=w>=3840?60:120;
            ByteBuffer[] frames={image(w,h,c,false),image(w,h,c,true)};
            try(NativeDetector d=new NativeDetector(library,320,true,0,1.5)){
                for(int i=0;i<20;i++)d.analyze(frames[i%2],w,h,w*c,c);
                double[] times=new double[count];double checksum=0;
                for(int i=0;i<count;i++){
                    long start=System.nanoTime();
                    NativeDetector.Result r=d.analyze(frames[i%2],w,h,w*c,c);
                    times[i]=(System.nanoTime()-start)/1e6;
                    checksum+=r.score();
                }
                Arrays.sort(times);
                System.out.printf(Locale.US,"%dx%d %s n=%d P50=%.3fms P95=%.3fms checksum=%.1f%n",
                        w,h,c==1?"GRAY":"BGR",count,times[count/2],times[(int)Math.ceil(count*.95)-1],checksum);
            }
        }
    }

    public static void main(String[] args) throws Exception {
        require(args.length==2,"usage: NativeSelfTest /abs/libfastframe_detector.so /abs/vectors.bin");
        vectors(args[0],args[1]);reference(args[0]);benchmark(args[0]);
    }
}

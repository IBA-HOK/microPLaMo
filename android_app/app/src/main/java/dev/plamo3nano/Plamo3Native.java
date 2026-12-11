package dev.plamo3nano;

public final class Plamo3Native {
    static {
        System.loadLibrary("plamo3_nano");
    }

    public interface TokenCallback {
        boolean onToken(String piece);
    }

    public interface ProgressCallback {
        void onProgress(int pct, String msg);
    }

    public static native long nativeOpen(String path, int maxCtx, int nThreads);
    public static native void nativeClose(long handle);
    public static native int nativeConvertSafetensors(
        String safetensorsPath,
        String tokenizerJsonlPath,
        String configJsonPath,
        String outP3qPath,
        ProgressCallback callback
    );
    public static native String nativeTranslate(
        long handle,
        String text,
        String srcLang,
        String tgtLang,
        String form,
        int maxNewTokens,
        TokenCallback callback
    );
    public static native String[] nativeTranslateBatch(
        long handle,
        String[] texts,
        String srcLang,
        String tgtLang,
        String form,
        int maxNewTokens
    );
}

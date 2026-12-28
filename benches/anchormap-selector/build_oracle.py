"""Build the pinned original CPU selector + diagnostic mode receipt. No download."""
import hashlib,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1])/"anchormap/_native"
out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True)
files={"anchor_native.cpp":"4070977bd69683cc7e27a75d36c0d35a6d8a17c0",
       "fft2d.hpp":"b16b6f7a0c6e4717074770d8796167b7fabc4e22",
       "pocketfft_hdronly.h":"5975f05f62ee1d53ae2e7f4a76630b0a7a721273"}
for name,sha in files.items():
    data=(root/name).read_bytes()
    assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==sha,name
    if name!="anchor_native.cpp":(out/name).write_bytes(data)
    else:
        marker=b"// ------------------------------------------------------------------------------------------------ point LMC"
        assert data.count(marker)==1;source=data.split(marker)[0]
        marker=b"double repulsion(Ctx& c, const float* y, float* rep) {"
        assert source.count(marker)==1
        source=source.replace(marker,b"thread_local int oracle_N=0;\n"+marker+b"\n    oracle_N=0;",1)
        marker=b"    const int G = N / 2 - 2;"
        assert source.count(marker)==1
        source=source.replace(marker,b"    oracle_N=N;\n"+marker,1)
wrapper=pathlib.Path(__file__).with_name("oracle_wrapper.cpp").read_bytes()
(out/"oracle.cpp").write_bytes(source+wrapper)
subprocess.run(["g++","-O2","-ffp-contract=off","-fopenmp","-fPIC","-shared","oracle.cpp","-o","oracle.so"],cwd=out,check=True)

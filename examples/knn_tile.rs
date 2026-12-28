use statfold::anchormap::exact_knn;
use std::{io::Write,time::Instant};
fn main(){
 let a:Vec<_>=std::env::args().collect();
 let n:usize=a[1].parse().unwrap();
 let d:usize=a[2].parse().unwrap();
 let mut r=0x47192baacc01u64;
 let x:Vec<f32>=(0..n*d).map(|i| {r^=r<<13;r^=r>>7;r^=r<<17;
 ((r%65535)as f32-32767.)/2048. + (i/d%7)as f32*0.13}).collect();
 let mut first=None;
 for i in 0..6 {
 let t=Instant::now();let v=exact_knn(&x,n,d,64.min(n-1)).unwrap();
 println!("round={i} ms={:.6}",t.elapsed().as_secs_f64()*1000.);
 if let Some(f)=&first{assert_eq!(f,&v)}else{first=Some(v);}
 }
 let (idx,dist)=first.unwrap();let mut f=std::fs::File::create(&a[3]).unwrap();
 for i in idx{f.write_all(&(i as u64).to_le_bytes()).unwrap();}
 for v in dist{f.write_all(&v.to_le_bytes()).unwrap();}
}

use statfold::anchormap::init::pca_scores;use std::{fs::File,io::Write};
fn wr(p:&str,x:impl IntoIterator<Item=f32>){let mut f=File::create(p).unwrap();for v in x{f.write_all(&v.to_le_bytes()).unwrap();}}
fn main(){for(n,d,k,name)in[(17usize,300usize,256usize,"dual"),(37,12,5,"cov")]{let x:Vec<_>=(0..n).flat_map(|i|(0..d).map(move|j|((i*11+j*7+i*j)%47)as f32/17.)).collect();let(y,nd)=pca_scores(&x,n,d,k).unwrap();println!("{name} n={n} d={d} outdim={nd}");wr(&format!("pca-{name}-x.f32"),x);wr(&format!("pca-{name}-out.f32"),y);}}

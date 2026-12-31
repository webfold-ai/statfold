//! Read the existing range benchmark CSV (trial, vector ns, cold ns, warm ns,
//! reads, bytes). Treat cold and warm contrasts as one predeclared family.
fn main() {
    let path = std::env::args().nth(1).expect("benchmark CSV");
    let rows = std::fs::read_to_string(path).unwrap();
    let differences: Vec<Vec<f64>> = rows
        .lines()
        .map(|line| {
            let c: Vec<f64> = line.split(',').map(|x| x.parse().unwrap()).collect();
            vec![c[2] - c[1], c[3] - c[1]]
        })
        .collect();
    let (stat, n, d) = statfold::workload::joint_sign_flip(&differences).unwrap();
    println!("trials={},joint_stat={stat},p={n}/{d}", differences.len());
}

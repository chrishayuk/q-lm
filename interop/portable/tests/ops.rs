use qlm_portable_experiment::{ir::*, tensor::*};
fn rnd(seed: &mut u64) -> f64 { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((*seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 3.7 }

#[test]
fn the_row_by_row_contraction_is_the_general_one_bit_for_bit() {
    let mut s = 7; for (r, c) in [(1, 1), (3, 5), (17, 17), (193, 211), (4, 0)] {
        let a = Tensor::f(vec![r], (0..r).map(|_| rnd(&mut s)).collect()); let b = Tensor::f(vec![r, c], (0..r * c).map(|_| rnd(&mut s)).collect());
        assert_eq!(contract(&a, &b, "i,ij->j").unwrap(), contract_general(&a, &b, "i,ij->j").unwrap());
    }
}
#[test]
fn contraction_names_its_axes() {
    let a = Tensor::f(vec![2, 2], vec![1., 2., 3., 4.]); let b = Tensor::f(vec![2], vec![10., 100.]);
    assert_eq!(contract(&a, &b, "ij,j->i").unwrap().fs().unwrap(), [210., 430.]); assert_eq!(contract(&a, &b, "ij,i->j").unwrap().fs().unwrap(), [310., 420.]);
    assert_eq!(contract(&a, &b, "ij,k->jik").unwrap().shape, [2, 2, 2]);
    for s in ["ii,i->i", "ij,j->k", "ij->i", "iJ,j->i", "ij,j,k->i"] { assert!(contract(&a, &b, s).is_err(), "{s}"); }
    assert!(contract(&a, &Tensor::f(vec![3], vec![0.; 3]), "ij,j->i").is_err());
}
#[test]
fn selection_order_ties_and_filters() {
    let s = Tensor::f(vec![6], vec![1., 3., 3., -1., f64::NEG_INFINITY, 3.]); let g = |c, k, t| select(&s, c, k, t).unwrap().is().unwrap().to_vec();
    assert_eq!(g(None, Keep::Finite, Ties::LowestIndex), [1, 2, 5, 0, 3]); assert_eq!(g(Some(2), Keep::Finite, Ties::LowestIndex), [1, 2]); assert_eq!(g(Some(2), Keep::Finite, Ties::HighestIndex), [5, 2]); assert_eq!(g(None, Keep::Positive, Ties::LowestIndex), [1, 2, 5, 0]);
    assert!(select(&Tensor::f(vec![0], vec![]), Some(4), Keep::Finite, Ties::LowestIndex).unwrap().is().unwrap().is_empty());
}
#[test]
fn broadcasting_take_and_refusals() {
    let m = Tensor::f(vec![2, 3], vec![1., 2., 3., 4., 5., 6.]); let r = Tensor::f(vec![3], vec![1., 0., -1.]); let k = Tensor::f(vec![2, 1], vec![10., 20.]);
    assert_eq!(arith(&m, &r, &Op::Add {}).unwrap().fs().unwrap(), [2., 2., 2., 5., 5., 5.]); assert_eq!(arith(&m, &k, &Op::Add {}).unwrap().fs().unwrap(), [11., 12., 13., 24., 25., 26.]);
    assert!(arith(&m, &Tensor::f(vec![2], vec![0.; 2]), &Op::Add {}).is_err()); assert!(arith(&m, &Tensor::i(vec![3], vec![0; 3]), &Op::Add {}).is_err());
    let i = |v: &[i64]| Tensor::i(vec![v.len()], v.to_vec()); assert_eq!(take(&m, &i(&[2, 0]), 1).unwrap().fs().unwrap(), [3., 1., 6., 4.]); assert!(take(&m, &i(&[2]), 0).is_err()); assert!(take(&m, &i(&[-1]), 0).is_err());
}

#[test]
fn grouping_sums_takes_maxima_and_refuses_a_key_out_of_range() {
    let v = Tensor::f(vec![4], vec![1.0, 2.0, -3.0, 0.5]); let k = Tensor::i(vec![4], vec![2, 0, 2, 0]);
    assert_eq!(group(&v, &k, Red::Sum, 4).unwrap().fs().unwrap(), &[2.5, 0.0, -2.0, 0.0]);
    assert_eq!(group(&v, &k, Red::Max, 4).unwrap().fs().unwrap(), &[2.0, f64::NEG_INFINITY, 1.0, f64::NEG_INFINITY]);
    assert!(group(&v, &k, Red::Sum, 2).is_err()); assert!(group(&v, &Tensor::i(vec![1], vec![0]), Red::Sum, 4).is_err());
}

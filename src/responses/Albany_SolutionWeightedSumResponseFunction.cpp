//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//


#include "Albany_SolutionWeightedSumResponseFunction.hpp"

#include "Albany_ThyraUtils.hpp"
#include "Albany_TpetraThyraUtils.hpp"
#include "MatrixMarket_Tpetra.hpp"
#include "Thyra_VectorStdOps.hpp"

namespace Albany
{

SolutionWeightedSumResponseFunction::
SolutionWeightedSumResponseFunction(const Teuchos::RCP<const Teuchos_Comm>& comm,
                                    const std::string& weightsFileName) :
  ScalarResponseFunction(comm),
  weightsFileName_(weightsFileName)
{
  // Nothing to be done here
}

void SolutionWeightedSumResponseFunction::
evaluateResponse(const double /*current_time*/,
    const Teuchos::RCP<const Thyra_Vector>& x,
    const Teuchos::RCP<const Thyra_Vector>& /*xdot*/,
    const Teuchos::RCP<const Thyra_Vector>& /*xdotdot*/,
		const Teuchos::Array<ParamVec>& /*p*/,
		const Teuchos::RCP<Thyra_Vector>& g)
{
  loadWeights(*x);
  evaluateResponseImpl(*x,*g);

  if (g_.is_null())
    g_ = Thyra::createMember(g->space());

  g_->assign(*g);
}

void SolutionWeightedSumResponseFunction::
evaluateTangent(const double alpha, 
		const double /* beta */,
		const double /*omega*/,
		const double /*current_time*/,
		bool /*sum_derivs*/,
    const Teuchos::RCP<const Thyra_Vector>& x,
    const Teuchos::RCP<const Thyra_Vector>& /*xdot*/,
    const Teuchos::RCP<const Thyra_Vector>& /*xdotdot*/,
		Teuchos::Array<ParamVec>& /*p*/,
    const int  /*parameter_index*/,
    const Teuchos::RCP<const Thyra_MultiVector>& Vx,
    const Teuchos::RCP<const Thyra_MultiVector>& /*Vxdot*/,
    const Teuchos::RCP<const Thyra_MultiVector>& /*Vxdotdot*/,
    const Teuchos::RCP<const Thyra_MultiVector>& /*Vp*/,
		const Teuchos::RCP<Thyra_Vector>& g,
		const Teuchos::RCP<Thyra_MultiVector>& gx,
		const Teuchos::RCP<Thyra_MultiVector>& gp)
{
  loadWeights(*x);

  // Evaluate response g
  if (!g.is_null()) {
    evaluateResponseImpl(*x,*g);
  }

  // Evaluate tangent of g: dg/dx*Vx + dg/dxdot*Vxdot + dg/dp*Vp
  //                      =    gx    +       0        +    gp
  // If Vx is null, Vx is the identity
  if (!gx.is_null()) {
    if (!Vx.is_null()) {
      Teuchos::Array<ST> dots;
      dots.resize(Vx->domain()->dim());
      Vx->dots(*w_,dots());
      for (int j=0; j<Vx->domain()->dim(); j++) {
        gx->col(j)->assign(dots[j]);
      }
    }
    else {
      for (int j=0; j<gx->domain()->dim(); j++) {
        gx->col(j)->assign(*w_);
      }
    }
    gx->scale(alpha);
  }
  
  if (!gp.is_null()) {
    gp->assign(0.0);
  }
}

void SolutionWeightedSumResponseFunction::
evaluateGradient(const double /* current_time */,
    const Teuchos::RCP<const Thyra_Vector>& x,
    const Teuchos::RCP<const Thyra_Vector>& /*xdot*/,
    const Teuchos::RCP<const Thyra_Vector>& /*xdotdot*/,
		const Teuchos::Array<ParamVec>& /* p */,
		const int  /*parameter_index*/,
		const Teuchos::RCP<Thyra_Vector>& g,
		const Teuchos::RCP<Thyra_MultiVector>& dg_dx,
		const Teuchos::RCP<Thyra_MultiVector>& dg_dxdot,
		const Teuchos::RCP<Thyra_MultiVector>& dg_dxdotdot,
		const Teuchos::RCP<Thyra_MultiVector>& dg_dp)
{
  loadWeights(*x);

  // Evaluate response g
  if (!g.is_null()) {
    evaluateResponseImpl(*x,*g);
  }

  // Evaluate dg/dx = w
  if (!dg_dx.is_null()) {
    for (int j=0; j<dg_dx->domain()->dim(); j++) {
      dg_dx->col(j)->assign(*w_);
    }
  }

  // Evaluate dg/dxdot
  if (!dg_dxdot.is_null()) {
    dg_dxdot->assign(0.0);
  }

  // Evaluate dg/dxdotdot
  if (!dg_dxdotdot.is_null()) {
    dg_dxdotdot->assign(0.0);
  }

  // Evaluate dg/dp
  if (!dg_dp.is_null()) {
    dg_dp->assign(0.0);
  }
}

void SolutionWeightedSumResponseFunction::
evaluateDistParamDeriv(
    const double /*current_time*/,
    const Teuchos::RCP<const Thyra_Vector>& /*x*/,
    const Teuchos::RCP<const Thyra_Vector>& /*xdot*/,
    const Teuchos::RCP<const Thyra_Vector>& /*xdotdot*/,
    const Teuchos::Array<ParamVec>& /*param_array*/,
    const std::string& /*dist_param_name*/,
    const Teuchos::RCP<Thyra_MultiVector>& dg_dp)
{
  // Evaluate response derivative dg_dp
  if (!dg_dp.is_null()) {
    dg_dp->assign(0.0);
  }
}

void SolutionWeightedSumResponseFunction::
evaluate_HessVecProd_xx(
    const double /* current_time */,
    const Teuchos::RCP<const Thyra_MultiVector>& /* v */,
    const Teuchos::RCP<const Thyra_Vector>& /* x */,
    const Teuchos::RCP<const Thyra_Vector>& /* xdot */,
    const Teuchos::RCP<const Thyra_Vector>& /* xdotdot */,
    const Teuchos::Array<ParamVec>& /* param_array */,
    const Teuchos::RCP<Thyra_MultiVector>& Hv_dp)
{
  if (!Hv_dp.is_null()) {
    Hv_dp->assign(0.0);
  }
}

void SolutionWeightedSumResponseFunction::
evaluate_HessVecProd_xp(
    const double /* current_time */,
    const Teuchos::RCP<const Thyra_MultiVector>& /* v */,
    const Teuchos::RCP<const Thyra_Vector>& /* x */,
    const Teuchos::RCP<const Thyra_Vector>& /* xdot */,
    const Teuchos::RCP<const Thyra_Vector>& /* xdotdot */,
    const Teuchos::Array<ParamVec>& /* param_array */,
    const std::string& /* dist_param_direction_name */,
    const Teuchos::RCP<Thyra_MultiVector>& Hv_dp)
{
  if (!Hv_dp.is_null()) {
    Hv_dp->assign(0.0);
  }
}

void SolutionWeightedSumResponseFunction::
evaluate_HessVecProd_px(
    const double /* current_time */,
    const Teuchos::RCP<const Thyra_MultiVector>& /* v */,
    const Teuchos::RCP<const Thyra_Vector>& /* x */,
    const Teuchos::RCP<const Thyra_Vector>& /* xdot */,
    const Teuchos::RCP<const Thyra_Vector>& /* xdotdot */,
    const Teuchos::Array<ParamVec>& /* param_array */,
    const std::string& /* dist_param_name */,
    const Teuchos::RCP<Thyra_MultiVector>& Hv_dp)
{
  if (!Hv_dp.is_null()) {
    Hv_dp->assign(0.0);
  }
}

void SolutionWeightedSumResponseFunction::
evaluate_HessVecProd_pp(
    const double /* current_time */,
    const Teuchos::RCP<const Thyra_MultiVector>& /* v */,
    const Teuchos::RCP<const Thyra_Vector>& /* x */,
    const Teuchos::RCP<const Thyra_Vector>& /* xdot */,
    const Teuchos::RCP<const Thyra_Vector>& /* xdotdot */,
    const Teuchos::Array<ParamVec>& /* param_array */,
    const std::string& /* dist_param_name */,
    const std::string& /* dist_param_direction_name */,
    const Teuchos::RCP<Thyra_MultiVector>& Hv_dp)
{
  if (!Hv_dp.is_null()) {
    Hv_dp->assign(0.0);
  }
}

void SolutionWeightedSumResponseFunction::
loadWeights (const Thyra_Vector& x)
{
  // File row i holds the weight for the solution dof with global id i, so
  // the file contents are independent of the parallel distribution. The
  // file is read on a contiguous map and matched to the solution map by
  // global id (rows without a corresponding dof are ignored).
  const auto map = getTpetraMap(x.space());
  Teuchos::RCP<const Tpetra_Map> fileMap;
  const auto tw =
      Tpetra::MatrixMarket::Reader<Tpetra_CrsMatrix>::readVectorFile(
          weightsFileName_, map->getComm(), fileMap);
  TEUCHOS_TEST_FOR_EXCEPTION(
      Tpetra_GO(fileMap->getGlobalNumElements()) <= map->getMaxAllGlobalIndex(),
      std::runtime_error,
      "Error! Weight vector file '" << weightsFileName_ <<
      "' has fewer rows than the largest solution dof global id.\n");
  auto w = Teuchos::rcp(new Tpetra_Vector(map));
  w->doImport(*tw, Tpetra_Import(fileMap, map), Tpetra::INSERT);
  w_ = createThyraVector(w);
}

void SolutionWeightedSumResponseFunction::
evaluateResponseImpl (
    const Thyra_Vector& x,
		Thyra_Vector& g)
{
  g.assign(w_->dot(x));
}

void
SolutionWeightedSumResponseFunction::
printResponse(Teuchos::RCP<Teuchos::FancyOStream> out)
{
  if (g_.is_null()) {
    *out << " the response has not been evaluated yet!";
    return;
  }

  std::size_t precision = 8;
  std::size_t value_width = precision + 4;
  int gsize = g_->space()->dim();

  for (int j = 0; j < gsize; j++) {
    *out << std::setw(value_width) << Thyra::get_ele(*g_,j);
    if (j < gsize-1)
      *out << ", ";
  }
}

} // namespace Albany

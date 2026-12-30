/*=========================================================================
 *
 *  Copyright NumFOCUS
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *         https://www.apache.org/licenses/LICENSE-2.0.txt
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 *=========================================================================*/

#include "itkCenteredAffineTransform.h"
#include "itkCenteredEuler3DTransform.h"
#include "itkComposeScaleSkewVersor3DTransform.h"
#include "itkGTest.h"

#include <algorithm>
#include <vector>

namespace
{
template <typename TTransform>
void
ExpectParameterJacobianMatchesFiniteDifferences(const std::vector<double> & values)
{
  const auto                          transform = TTransform::New();
  typename TTransform::ParametersType parameters(transform->GetNumberOfParameters());
  ASSERT_EQ(values.size(), parameters.size());
  std::copy(values.cbegin(), values.cend(), parameters.begin());
  transform->SetParameters(parameters);

  typename TTransform::InputPointType point;
  for (unsigned int i = 0; i < TTransform::InputSpaceDimension; ++i)
  {
    point[i] = 30.0 - 25.0 * i;
  }

  typename TTransform::JacobianType jacobian;
  transform->ComputeJacobianWithRespectToParameters(point, jacobian);

  constexpr double delta{ 1e-5 };
  for (unsigned int k = 0; k < parameters.size(); ++k)
  {
    auto shifted = parameters;
    shifted[k] = parameters[k] + delta;
    transform->SetParameters(shifted);
    const auto plusPoint = transform->TransformPoint(point);
    shifted[k] = parameters[k] - delta;
    transform->SetParameters(shifted);
    const auto minusPoint = transform->TransformPoint(point);

    for (unsigned int i = 0; i < TTransform::OutputSpaceDimension; ++i)
    {
      EXPECT_NEAR(jacobian[i][k], (plusPoint[i] - minusPoint[i]) / (2.0 * delta), 1e-5)
        << "output " << i << ", parameter " << k;
    }
  }
}
} // namespace

TEST(TransformParameterJacobian, CenteredAffineTransform)
{
  ExpectParameterJacobianMatchesFiniteDifferences<itk::CenteredAffineTransform<double, 2>>(
    { 1.1, 0.2, -0.1, 0.9, 12.0, -7.0, 3.0, 4.0 });
  ExpectParameterJacobianMatchesFiniteDifferences<itk::CenteredAffineTransform<double, 3>>(
    { 1.1, 0.2, -0.1, 0.1, 0.9, 0.3, -0.2, 0.1, 1.2, 12.0, -7.0, 5.0, 3.0, 4.0, -2.0 });
}

TEST(TransformParameterJacobian, ComposeScaleSkewVersor3DTransform)
{
  ExpectParameterJacobianMatchesFiniteDifferences<itk::ComposeScaleSkewVersor3DTransform<double>>(
    { 0.3, -0.2, 0.4, 3.0, 4.0, -2.0, 1.1, 0.9, 1.2, 0.1, -0.2, 0.3 });
}

TEST(TransformParameterJacobian, CenteredEuler3DTransform)
{
  ExpectParameterJacobianMatchesFiniteDifferences<itk::CenteredEuler3DTransform<double>>(
    { 0.3, -0.2, 0.4, 12.0, -7.0, 5.0, 3.0, 4.0, -2.0 });
}

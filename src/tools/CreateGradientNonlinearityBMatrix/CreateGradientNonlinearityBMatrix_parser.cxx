#include "CreateGradientNonlinearityBMatrix_parser.h"
#include <algorithm>
#include <ctype.h>






CreateGradientNonlinearityBMatrix_PARSER::CreateGradientNonlinearityBMatrix_PARSER( int argc , char * argv[] )
{
    CreateParserandFillText(argc,argv);    
    this->Parse(argc,argv);
    
           
    if( argc == 1 )
    {
        this->PrintMenu( std::cout, 5, false );
        exit(EXIT_SUCCESS);
    }
    
    if(checkIfAllRequiredParamsAreEntered()==0)
    {
        std::cout<<"Not all the required Parameters are entered! Exiting!"<<std::endl;
        exit(EXIT_FAILURE);
    }   
} 


CreateGradientNonlinearityBMatrix_PARSER::~CreateGradientNonlinearityBMatrix_PARSER()
{       
}


void CreateGradientNonlinearityBMatrix_PARSER::CreateParserandFillText(int argc, char* argv[])
{  
    this->SetCommand( argv[0] );
 
    std::string commandDescription = std::string( "This program generates the HCP style gradient deviation tensor from gradient nonlinearity information.  " );
    
    this->SetCommandDescription( commandDescription );    
    this->InitializeCommandLineOptions();        
}


void CreateGradientNonlinearityBMatrix_PARSER::InitializeCommandLineOptions()
{
    typedef itk::ants::CommandLineParser::OptionType OptionType;
   
    {
        std::string description = std::string( "Final processed b=0 NIFTI image.  This image might be in native space or aligned to another image (such as ana anatomical). The gradient deviation tensor will be generated in this space. " );
 
        OptionType::Pointer option = OptionType::New();
        option->SetShortName( 'f');
        option->SetLongName( "final_image");
        option->SetDescription( description );        
        this->AddOption( option );
    }


    {
        std::string description = std::string( "Initial b=0 NIFTI image. Optional. If not provided, the code will assume the final image is in native space. This image should pretty much be the raw DWIs. Without --transform, the initial image is rigidly registered to the final image." );
 
        OptionType::Pointer option = OptionType::New();
        option->SetShortName( 'i');
        option->SetLongName( "initial_image");
        option->SetDescription( description );        
        this->AddOption( option );
    }


    {
        std::string description = std::string( "Gradient Nonlinearity information. Either a manufacturer coeff file, TORTOISE gcal file or an ITK format gradwarp dispalcement field." );

        OptionType::Pointer option = OptionType::New();
        option->SetShortName( 'g');
        option->SetLongName( "nonlinearity");
        option->SetDescription( description );        
        this->AddOption( option );
    }

    {
        std::string description = std::string( "Transform that maps points of the final image to points of the initial image, as given to antsApplyTransforms to resample the initial image onto the final image's grid: an ITK transform file, a displacement field image, or \"identity\". Repeat the option to give several, in antsApplyTransforms order; [file,1] uses the inverse. When given, the initial and final images are not registered. The L matrices are rotated by the rotation closest to the composed linear transforms; displacement fields only move the points where the gradient nonlinearity is evaluated. Requires -i." );

        OptionType::Pointer option = OptionType::New();
        option->SetShortName( 't');
        option->SetLongName( "transform");
        option->SetDescription( description );
        this->AddOption( option );
    }

    {
        std::string description = std::string( "Is the scanner a GE. Optional. If not provided, the code will assume NONGE." );

        OptionType::Pointer option = OptionType::New();
        option->SetLongName( "isGE");
        option->SetDescription( description );        
        this->AddOption( option );
    }
}


std::string CreateGradientNonlinearityBMatrix_PARSER::getFinalImageName()
{
    OptionType::Pointer option = this->GetOption( "final_image");
    if(option->GetNumberOfFunctions())
        return option->GetFunction(0)->GetName();
    else
       return std::string("");
}



std::string CreateGradientNonlinearityBMatrix_PARSER::getInitialImageName()
{
    OptionType::Pointer option = this->GetOption( "initial_image");
    if(option->GetNumberOfFunctions())
        return option->GetFunction(0)->GetName();
    else
       return std::string("");
}


std::string CreateGradientNonlinearityBMatrix_PARSER::getNonlinearity()
{
    OptionType::Pointer option = this->GetOption( "nonlinearity");
    if(option->GetNumberOfFunctions())
        return option->GetFunction(0)->GetName();
    else
       return std::string("");
}


std::vector<std::pair<std::string,bool> > CreateGradientNonlinearityBMatrix_PARSER::getTransforms()
{
    // The parser keeps repeated options last-given first: return them in the order given.
    std::vector<std::pair<std::string,bool> > transforms;
    OptionType::Pointer option = this->GetOption( "transform");
    for(int n=int(option->GetNumberOfFunctions())-1;n>=0;n--)
    {
        auto function = option->GetFunction(n);
        if(function->GetNumberOfParameters()==0)
            transforms.push_back({function->GetName(),false});
        else
        {
            bool invert = function->GetNumberOfParameters()>1 && atoi(function->GetParameter(1).c_str());
            transforms.push_back({function->GetParameter(0),invert});
        }
    }
    return transforms;
}


bool CreateGradientNonlinearityBMatrix_PARSER::getIsGE()
{
    OptionType::Pointer option = this->GetOption( "isGE");
    if(option->GetNumberOfFunctions())
        return (bool)(atoi(option->GetFunction(0)->GetName().c_str()));
    else
       return 0;
}


bool CreateGradientNonlinearityBMatrix_PARSER::checkIfAllRequiredParamsAreEntered()
{
    
    if(this->getFinalImageName()==std::string(""))
    {
        std::cout<<"Final image name not entered...Exiting..."<<std::endl;
        return 0;
    }

    if(this->getNonlinearity()==std::string(""))
    {
        std::cout<<"Gradient nonlinearity information not entered...Exiting..."<<std::endl;
        return 0;
    }

    if(this->getTransforms().size() && this->getInitialImageName()==std::string(""))
    {
        std::cout<<"--transform needs the initial image (-i)...Exiting..."<<std::endl;
        return 0;
    }


    return 1;
}





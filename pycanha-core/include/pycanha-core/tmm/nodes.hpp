
/// C++ Implementation of Nodes
/**
 * Contain all the information regarding the thermal nodes in such a way that it
 * can be easily an efficiently readed by the solvers. The class itself ensures
 * that the nodes are always ordered in the same way according to their user
 * node number and their type.
 *
 * There are three types of storage for the properties of the nodes:
 * - Dense (std::vector<Type>)
 * - Load (std::vector<double>, either empty or dense)
 * - Sparse (Eigen::SparseVector<Type>)
 *
 * The dense storage is reserved for node attributes that are always defined, as
 * the user number, the temperature and the thermal capacity.
 * The dense container might change in the future but is guarantee to be memory
 * contiguous and ordered according to the internal numbering scheme explained
 * below.
 *
 * The loads qs, qa, qe, qi and qr are each either empty (no storage, every
 * value reads as zero) or dense (one value per node, in internal order). An
 * empty load becomes dense the first time a non-zero value is set or a
 * pointer to one of its values is requested, and then stays dense. So no
 * pointer into a load ever exists while it is empty, and a load only ever
 * allocates when it goes from empty to dense: setting a value never moves the
 * values that pointers already refer to.
 *
 * The sparse storage is used for node attributes that are tipically zero,
 * including the a, fx, fy, fz, eps and aph. This type of
 * storage is also used for the literals. Tipically the attributes are just
 * numbers, but some of them might be defined by formula. The formula in these
 * cases is saved as a string in a sparse vector. The order of these vector is
 * also based on the internal node number but the storage is handled by an Eigen
 * Sparse Vector (see
 * https://eigen.tuxfamily.org/dox/classEigen_1_1SparseVector.html for more
 * info).
 *
 * The class handles automatically the order of the vectors. The order (also
 * called internal node number) can not be changed and is based on the user node
 * number and the type of the node. The 'diffusive' nodes are placed before the
 * boundary and both 'blocks' are ordered according to the user node number.
 * Therefore inserting a lot of nodes in a different order as the class handle
 * it might be slow as the containers needs to be resized and reordered.
 *
 * As an example, the following nodes: D100, D101, B102, D103, D500, B600, D700
 * would be stored internally:
 *
 * - T_vector: [T100, T101, T103, T500, T700, T102, T600]
 * - C_vector: [C100, C101, C103, C500, C700, C102, C600]
 * - etc..
 */

#pragma once
#include <Eigen/Sparse>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/literalstring.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha {

class Couplings;
class Node;
class Nodes {
    friend class Node;
    friend class Couplings;
    friend class ThermalNetwork;
    friend class ThermalMathematicalModel;

  public:
    int estimated_number_of_nodes{100};  // TODO: Is this useful? Delete?

  private:
    /**
     * Variable to store the shared_pointer to the instance.
     * When the instance is destroyed, so is the shared pointer.
     * All the references to the instance in Node are through weak_ptr
     * so the node automatically knows that it doesn't belong to any Nodes
     */
    std::shared_ptr<Nodes> _self_pointer;

    /**
     * Keys of the diffusive nodes, sorted. The key of a ROOT node is its
     * number; a submodel node's key encodes the submodel and the number
     * (see submodels.hpp), so sorting by key keeps ROOT first and each
     * submodel contiguous and sorted by number.
     */
    std::vector<NodeKey> _diff_node_keys;

    /// Keys of the boundary nodes, sorted the same way.
    std::vector<NodeKey> _bound_node_keys;

    // The concatenated vector [_diff_node_keys, _bound_node_keys] holds the
    // key of every node of the model in internal order.

    /// Names and ids of the submodels.
    SubmodelRegistry _submodels;

  public:
    // NOLINTBEGIN(readability-identifier-naming)
    // Dense storage for vectors used directly by the solvers
    std::vector<double>
        T_vector;  ///< Temperature [K] vector ordered by internal node number.
    std::vector<double> C_vector;  ///< Thermal capacity [J/K] vector ordered by
                                   ///< internal node number.
    // NOLINTEND(readability-identifier-naming)

    // Load storage: empty (all zero) or one value per node, ordered by
    // internal node number.
    std::vector<double> qs_vector;  ///< Solar load [W].
    std::vector<double> qa_vector;  ///< Albedo load [W].
    std::vector<double> qe_vector;  ///< Earth IR load [W].
    std::vector<double> qi_vector;  ///< Internal load [W].
    std::vector<double> qr_vector;  ///< Other load [W].

    // Sparse storage for attributes that are typically 0
    Eigen::SparseVector<double> a_vector;  ///< Area [m^2] sparse vector ordered
                                           ///< by internal node number.
    Eigen::SparseVector<double>
        fx_vector;  ///< X coordinate [m] sparse vector ordered by internal node
                    ///< number.
    Eigen::SparseVector<double>
        fy_vector;  ///< Y coordinate [m] sparse vector ordered by internal node
                    ///< number.
    Eigen::SparseVector<double>
        fz_vector;  ///< Z coordinate [m] sparse vector ordered by internal node
                    ///< number.
    Eigen::SparseVector<double>
        eps_vector;  ///< IR emissivity sparse vector ordered by internal node
                     ///< number.
    Eigen::SparseVector<double>
        aph_vector;  ///< Solar absortivity sparse vector ordered by internal
                     ///< node number.

    // Literals storage, typically empty
    // NOLINTBEGIN(readability-identifier-naming)
    Eigen::SparseVector<LiteralString>
        literals_C;  ///< Thermal capacity literal sparse vector ordered by
                     ///< internal node number.
    // NOLINTEND(readability-identifier-naming)
    Eigen::SparseVector<LiteralString>
        literals_qs;  ///< Solar load literal sparse vector ordered by internal
                      ///< node number.
    Eigen::SparseVector<LiteralString>
        literals_qa;  ///< Albedo load literal sparse vector ordered by internal
                      ///< node number.
    Eigen::SparseVector<LiteralString>
        literals_qe;  ///< Earth IR load literal sparse vector ordered by
                      ///< internal node number.
    Eigen::SparseVector<LiteralString>
        literals_qi;  ///< Internal load literal sparse vector ordered by
                      ///< internal node number.
    Eigen::SparseVector<LiteralString>
        literals_qr;  ///< Other load literal sparse vector ordered by internal
                      ///< node number.
    Eigen::SparseVector<LiteralString>
        literals_a;  ///< Area literal sparse vector ordered by internal node
                     ///< number.
    Eigen::SparseVector<LiteralString>
        literals_fx;  ///< X coordinate literal sparse vector ordered by
                      ///< internal node number.
    Eigen::SparseVector<LiteralString>
        literals_fy;  ///< Y coordinate literal sparse vector ordered by
                      ///< internal node number.
    Eigen::SparseVector<LiteralString>
        literals_fz;  ///< Z coordinate literal sparse vector ordered by
                      ///< internal node number.
    Eigen::SparseVector<LiteralString>
        literals_eps;  ///< IR emissivity literal sparse vector ordered by
                       ///< internal node number.
    Eigen::SparseVector<LiteralString>
        literals_aph;  ///< Solar absortivity literal sparse vector ordered by
                       ///< internal node number.

  private:
    /**
     * Node number -> internal index of the nodes of one submodel. A flat
     * table when the numbers are dense enough: entry (number - base) holds
     * the internal index, or -1 for a number that is not a node; one memory
     * read per lookup, and a rebuild is a single pass over the nodes. A hash
     * map otherwise. The opposite direction needs no map: the keys are
     * stored in internal order.
     */
    struct NumberTable {
        // A few multiply-xorshift steps: spreads numbers with trailing zero
        // bits (multiples of 1000, say) over the buckets, and is cheap enough
        // that the inlined lookup needs no extra registers on its dense path.
        struct NumberHash {
            [[nodiscard]] std::size_t operator()(
                NodeNum node_num) const noexcept {
                auto bits = static_cast<std::uint64_t>(node_num);
                bits ^= bits >> 33U;
                bits *= 0xff51afd7ed558ccdULL;
                bits ^= bits >> 33U;
                return static_cast<std::size_t>(bits);
            }
        };

        // The members a lookup reads come first, next to each other.
        std::vector<std::int32_t> dense;
        NodeNum base{0};
        bool dense_mapped{true};
        std::unordered_map<NodeNum, Index, NumberHash> sparse;

        // Defined here: it is on the path of every lookup by number.
        [[nodiscard]] std::optional<Index> find(NodeNum node_num) const {
            if (dense_mapped) {
                const Index offset = node_num - base;
                if (offset < 0 || offset >= std::ssize(dense)) {
                    return std::nullopt;
                }
                const std::int32_t index =
                    dense[static_cast<std::size_t>(offset)];
                if (index < 0) {
                    return std::nullopt;
                }
                return Index{index};
            }
            const auto it = sparse.find(node_num);
            if (it == sparse.end()) {
                return std::nullopt;
            }
            return it->second;
        }
        /// Records one node; false when a flat table would have to grow
        /// past @p limit entries (the caller rebuilds instead).
        [[nodiscard]] bool store(NodeNum node_num, Index index, Index limit);
        /// Empties the table and sizes it for @p count numbers in
        /// [@p lowest, @p highest].
        void reset(NodeNum lowest, NodeNum highest, Index count, Index limit);
        /// Records a sorted run of keys of one table, after reset(): the
        /// number of keys[i] is keys[i] - @p offset and its internal index
        /// @p first_index + i.
        void fill(std::span<const NodeKey> keys, NodeKey offset,
                  Index first_index);
    };

    /// The ROOT nodes' table. Rebuilt on demand after a structure change.
    mutable NumberTable _root_table;
    /// One table per submodel id (entry 0, ROOT, unused).
    mutable std::vector<NumberTable> _submodel_tables;

    /**
     * Bumped by every change of the node structure: a node added, removed or
     * moved. Whatever depends on the structure (the node number map here, the
     * coupling matrix sizes, an initialised solver) remembers the version it
     * was built for and compares.
     */
    std::uint64_t _structure_version{0};

    /// The structure version the node number map was built for.
    mutable std::uint64_t _mapped_version{0};

    /**
     * Coupling containers that index their matrices by this instance's
     * internal node order, linked through Couplings itself (an intrusive list,
     * so registering never allocates). A node inserted in the middle of its
     * block, or removed, moves the internal index of the nodes after it; each
     * of them is told so right away and remaps its stored couplings.
     */
    Couplings* _first_observer{nullptr};

  public:
    // Constructors

    /// Default constructor.
    /**
     * Create a blank instance of Thermal Nodes. It also creates blank instances
     * of conductive and radiative couplings. The couplings can be accessed
     * through the pointers or the get methods.
     */
    Nodes();

    /// Destructor
    ~Nodes();

    // Copy Constructor
    Nodes(const Nodes& other);

    // Copy Assignment Operator
    Nodes& operator=(const Nodes& other);

    // Move Constructor
    Nodes(Nodes&& other) noexcept;

    // Move Assignment Operator
    Nodes& operator=(Nodes&& other) noexcept;

    // Node handlers

    /// Method to add a new node.
    /**
     * The information of the node is copied to Nodes. The structure of Nodes
     * is automatically rearanged to follow the correct internal order.
     * Additionally the struture of the conductive and radiative couplings is
     * also rearranged to match the new order.
     *
     * IMPORTANT: The method will modify the instance of the node used as
     * argument. Typically the node input argument is not associated with Nodes,
     * and the node attributes are locally stored in the node. After copying the
     * attributes of the node to Nodes, the local storage of the input node is
     * deleted and the node is associated to the Nodes instance.
     */
    void add_node(Node& node);

    /// Method to add a several nodes contained in a std::vector.
    /**
     * Currently, the implementation is just an iteration from the begining to
     * the end of the node vector, calling Nodes::add_node for each element.
     *
     * In the future, some optimization might be implemented, so inserting a
     * large number of nodes will be more efficient through this method.
     */
    void add_nodes(std::vector<Node>& node_vector);

    /// Method to add a batch of nodes of one type from arrays.
    /**
     * Nothing is copied from the batch except into the node storage itself.
     * A batch sorted by increasing number, all above the numbers already
     * stored in its block, is appended: O(k), plus O(boundary nodes) for a
     * diffusive batch. Any other batch is sorted and merged in, one linear
     * pass over every stored attribute.
     *
     * Rejected, and reported: every copy of a number repeated in the batch, a
     * number that is already a node, and the whole batch when its type is not
     * 'D' or 'B' or an attribute span does not match the numbers in length.
     * The node number map is updated in place on an append, and left for the
     * next lookup to rebuild otherwise. Pointers into the attribute storage
     * (the *_value_ref getters) are invalidated.
     */
    BulkReport add_nodes(const NodeBatch& batch);

    /// Adds a node to a submodel; ROOT_SUBMODEL is add_node(node). A node
    /// for a submodel that does not exist is not inserted (ERROR log).
    void add_node(Node& node, SubmodelId submodel);

    /// add_nodes(batch) into one submodel. A submodel that does not exist
    /// rejects the whole batch.
    BulkReport add_nodes(const NodeBatch& batch, SubmodelId submodel);

    /// add_nodes(batch) with one submodel per node, same length as the
    /// numbers. An entry for a submodel that does not exist is rejected;
    /// "repeated" means the same number twice in the same submodel.
    BulkReport add_nodes(const NodeBatch& batch,
                         std::span<const SubmodelId> submodels);

    /// Reserves storage for @p num_nodes nodes in total, so that adding them
    /// one by one or in several batches never reallocates the dense vectors.
    /// Growing the storage moves the values and invalidates the pointers into
    /// them, so it changes structure_version().
    void reserve(Index num_nodes);

    /// Method to delete a node of the model.
    /**
     * The node is deleted and the structure of Nodes is rearranged. The
     * corresponding rows and columns of the linear and radiative couplings are
     * also deleted, so any information regarding the links of the deleted node
     * with other nodes of the model is also deleted.
     */
    void remove_node(NodeNum node_num);
    /// remove_node for node (number, submodel).
    void remove_node(NodeNum node_num, SubmodelId submodel);

    // Submodels

    /**
     * Adds an empty submodel and returns its id. Names are case-insensitive
     * and stored in lower case; they start with a letter and hold only
     * letters, digits and '_'; "root" is ROOT's. Throws
     * std::invalid_argument for an invalid or taken name, std::length_error
     * once every id (1..32767) has been used: ids are never reused.
     */
    SubmodelId add_submodel(std::string_view name);

    /// Renames a submodel; its id and nodes stay. Throws
    /// std::invalid_argument for ROOT, an unknown id or a bad name.
    void rename_submodel(SubmodelId submodel, std::string_view name);

    /**
     * Removes a submodel with all its nodes in one pass, as removing those
     * nodes one by one would: their couplings go with them. Throws
     * std::invalid_argument for ROOT or an unknown id.
     */
    void remove_submodel(SubmodelId submodel);

    /// The id of a submodel name (any case); "root" gives ROOT_SUBMODEL.
    [[nodiscard]] std::optional<SubmodelId> submodel_id(
        std::string_view name) const;
    /// The stored (lower-case) name; throws std::invalid_argument for an
    /// unknown id.
    [[nodiscard]] const std::string& submodel_name(SubmodelId submodel) const;
    /// Every existing submodel, ROOT first, then by id.
    [[nodiscard]] std::vector<SubmodelId> submodel_ids() const;
    [[nodiscard]] const SubmodelRegistry& submodels() const noexcept;
    /// Whether any node belongs to a submodel other than ROOT.
    [[nodiscard]] bool has_submodel_nodes() const noexcept;

    // Attribute getters and setters
    char get_type(NodeNum node_num);  ///< Type getter.
    // NOLINTBEGIN(readability-identifier-naming)
    double get_T(NodeNum node_num);  ///< Temperature [K] getter.
    double get_C(NodeNum node_num);  ///< Thermal capacity [J/K] getter.
    // NOLINTEND(readability-identifier-naming)
    double get_qs(NodeNum node_num);   ///< Solar load [W] getter.
    double get_qa(NodeNum node_num);   ///< Albedo load [W] getter.
    double get_qe(NodeNum node_num);   ///< Earth IR load [W] getter.
    double get_qi(NodeNum node_num);   ///< Internal load [W] getter.
    double get_qr(NodeNum node_num);   ///< Other load [W] getter.
    double get_a(NodeNum node_num);    ///< Area [m^2] getter.
    double get_fx(NodeNum node_num);   ///< X coordinate [m] getter.
    double get_fy(NodeNum node_num);   ///< Y coordinate [m] getter.
    double get_fz(NodeNum node_num);   ///< Z coordinate [m] getter.
    double get_eps(NodeNum node_num);  ///< IR emissivity getter.
    double get_aph(NodeNum node_num);  ///< Solar absortivity getter.

    // NOLINTBEGIN(readability-identifier-naming)
    std::string get_literal_C(
        NodeNum node_num) const;  ///< Literal thermal capacity getter.
    // NOLINTEND(readability-identifier-naming)

    /// Type setter: 'D' diffusive, 'B' boundary. The node moves to the other
    /// block, which reorders every node and coupling once; for many nodes
    /// use set_types, which does it once for all of them.
    bool set_type(NodeNum node_num, char type);

    /**
     * Changes the type of many nodes at once ('D' diffusive, 'B' boundary).
     * Each node keeps its attributes and couplings; the nodes and the
     * coupling matrices are reordered in a single pass, O(nodes + couplings).
     * Unknown node numbers are rejected and reported; a node that already
     * has the type is accepted unchanged.
     */
    BulkReport set_types(std::span<const NodeNum> node_nums, char type);
    /// The same for nodes of one submodel, or of one submodel per node.
    BulkReport set_types(std::span<const NodeNum> node_nums, char type,
                         SubmodelId submodel);
    BulkReport set_types(std::span<const NodeNum> node_nums, char type,
                         std::span<const SubmodelId> submodels);
    // NOLINTBEGIN(readability-identifier-naming)
    bool set_T(NodeNum node_num, double T);  ///< Temperature [K] setter.
    bool set_C(NodeNum node_num, double C);  ///< Thermal capacity [J/K] setter.
    // NOLINTEND(readability-identifier-naming)
    bool set_qs(NodeNum node_num,
                double value);  ///< Solar load [W] setter.
    bool set_qa(NodeNum node_num,
                double value);  ///< Albedo load [W] setter.
    bool set_qe(NodeNum node_num,
                double value);  ///< Earth IR load [W] setter.
    bool set_qi(NodeNum node_num,
                double value);                    ///< Internal load [W] setter.
    bool set_qr(NodeNum node_num, double value);  ///< Other load [W] setter.
    bool set_a(NodeNum node_num, double value);   ///< Area [m^2] setter.
    bool set_fx(NodeNum node_num, double value);  ///< X coordinate [m] setter.
    bool set_fy(NodeNum node_num, double value);  ///< Y coordinate [m] setter.
    bool set_fz(NodeNum node_num, double value);  ///< Z coordinate [m] setter.
    bool set_eps(NodeNum node_num,
                 double value);  ///< IR emissivity setter.
    bool set_aph(NodeNum node_num,
                 double value);  ///< Solar absortivity setter.

    // The same, for node (number, submodel); ROOT_SUBMODEL means ROOT.
    // NOLINTBEGIN(readability-identifier-naming)
    double get_T(NodeNum node_num, SubmodelId submodel);
    double get_C(NodeNum node_num, SubmodelId submodel);
    double get_qs(NodeNum node_num, SubmodelId submodel);
    double get_qa(NodeNum node_num, SubmodelId submodel);
    double get_qe(NodeNum node_num, SubmodelId submodel);
    double get_qi(NodeNum node_num, SubmodelId submodel);
    double get_qr(NodeNum node_num, SubmodelId submodel);
    double get_a(NodeNum node_num, SubmodelId submodel);
    double get_fx(NodeNum node_num, SubmodelId submodel);
    double get_fy(NodeNum node_num, SubmodelId submodel);
    double get_fz(NodeNum node_num, SubmodelId submodel);
    double get_eps(NodeNum node_num, SubmodelId submodel);
    double get_aph(NodeNum node_num, SubmodelId submodel);
    bool set_T(NodeNum node_num, double value, SubmodelId submodel);
    bool set_C(NodeNum node_num, double value, SubmodelId submodel);
    bool set_qs(NodeNum node_num, double value, SubmodelId submodel);
    bool set_qa(NodeNum node_num, double value, SubmodelId submodel);
    bool set_qe(NodeNum node_num, double value, SubmodelId submodel);
    bool set_qi(NodeNum node_num, double value, SubmodelId submodel);
    bool set_qr(NodeNum node_num, double value, SubmodelId submodel);
    bool set_a(NodeNum node_num, double value, SubmodelId submodel);
    bool set_fx(NodeNum node_num, double value, SubmodelId submodel);
    bool set_fy(NodeNum node_num, double value, SubmodelId submodel);
    bool set_fz(NodeNum node_num, double value, SubmodelId submodel);
    bool set_eps(NodeNum node_num, double value, SubmodelId submodel);
    bool set_aph(NodeNum node_num, double value, SubmodelId submodel);
    double* get_T_value_ref(NodeNum node_num, SubmodelId submodel);
    double* get_C_value_ref(NodeNum node_num, SubmodelId submodel);
    double* get_qs_value_ref(NodeNum node_num, SubmodelId submodel);
    double* get_qa_value_ref(NodeNum node_num, SubmodelId submodel);
    double* get_qe_value_ref(NodeNum node_num, SubmodelId submodel);
    double* get_qi_value_ref(NodeNum node_num, SubmodelId submodel);
    double* get_qr_value_ref(NodeNum node_num, SubmodelId submodel);
    double* get_a_value_ref(NodeNum node_num, SubmodelId submodel);
    double* get_fx_value_ref(NodeNum node_num, SubmodelId submodel);
    double* get_fy_value_ref(NodeNum node_num, SubmodelId submodel);
    double* get_fz_value_ref(NodeNum node_num, SubmodelId submodel);
    double* get_eps_value_ref(NodeNum node_num, SubmodelId submodel);
    double* get_aph_value_ref(NodeNum node_num, SubmodelId submodel);
    char get_type(NodeNum node_num, SubmodelId submodel);
    bool set_type(NodeNum node_num, char type, SubmodelId submodel);
    std::string get_literal_C(NodeNum node_num, SubmodelId submodel) const;
    bool set_literal_C(NodeNum node_num, const std::string& str,
                       SubmodelId submodel);
    // NOLINTEND(readability-identifier-naming)

    // NOLINTBEGIN(readability-identifier-naming)
    bool set_literal_C(
        NodeNum node_num,
        const std::string& str);  ///< Literal thermal capacity setter.

    double* get_T_value_ref(
        NodeNum node_num);  ///< Pointer where the temperature value is stored.
    double* get_C_value_ref(
        NodeNum node_num);  ///< Pointer where the capacity value is stored.
    // NOLINTEND(readability-identifier-naming)
    // Pointers to a load value. An empty load becomes dense first, so the
    // pointer stays valid until a node is added or removed.
    double* get_qs_value_ref(NodeNum node_num);  ///< Solar load [W].
    double* get_qa_value_ref(NodeNum node_num);  ///< Albedo load [W].
    double* get_qe_value_ref(NodeNum node_num);  ///< Earth IR load [W].
    double* get_qi_value_ref(NodeNum node_num);  ///< Internal load [W].
    double* get_qr_value_ref(NodeNum node_num);  ///< Other load [W].
    double* get_a_value_ref(
        NodeNum node_num);  ///< Area [m^2] pointer to the value. Note: Values
                            ///< are store in sparse vectors. Calling this
                            ///< function will create a zero value in the matrix
                            ///< if not exist.
    double* get_fx_value_ref(
        NodeNum node_num);  ///< X coordinate [m] pointer to the value. Note:
                            ///< Values are store in sparse vectors. Calling
                            ///< this function will create a zero value in the
                            ///< matrix if not exist.
    double* get_fy_value_ref(
        NodeNum node_num);  ///< Y coordinate [m] pointer to the value. Note:
                            ///< Values are store in sparse vectors. Calling
                            ///< this function will create a zero value in the
                            ///< matrix if not exist.
    double* get_fz_value_ref(
        NodeNum node_num);  ///< Z coordinate [m] pointer to the value. Note:
                            ///< Values are store in sparse vectors. Calling
                            ///< this function will create a zero value in the
                            ///< matrix if not exist.
    double* get_eps_value_ref(
        NodeNum node_num);  ///< IR emissivity pointer to the value. Note:
                            ///< Values are store in sparse vectors. Calling
                            ///< this function will create a zero value in the
                            ///< matrix if not exist.
    double* get_aph_value_ref(
        NodeNum node_num);  ///< Solar absortivity pointer to the value. Note:
                            ///< Values are store in sparse vectors. Calling
                            ///< this function will create a zero value in the
                            ///< matrix if not exist.

    std::optional<Index> get_idx_from_node_num(NodeNum node_num) const;
    ///< Get internal node numbre from user number.
    std::optional<Index> get_idx_from_node_num(NodeNum node_num,
                                               SubmodelId submodel) const;
    /// The number of the node at internal index @p idx. Throws
    /// std::logic_error when that node belongs to a submodel: use
    /// get_node_num_sm_from_idx.
    std::optional<NodeNum> get_node_num_from_idx(Index idx) const;
    /// The number and submodel of the node at internal index @p idx.
    [[nodiscard]] std::optional<std::pair<NodeNum, SubmodelId>>
    get_node_num_sm_from_idx(Index idx) const;
    /// The node at internal index @p idx as text: "12" for a ROOT node,
    /// "panel:12" for one of submodel "panel"; empty for a bad index.
    [[nodiscard]] std::string node_label_from_idx(Index idx) const;
    /// A node as text, as node_label_from_idx; "#7:12" for an unknown
    /// submodel id 7. The node need not exist.
    [[nodiscard]] std::string node_label(NodeNum node_num,
                                         SubmodelId submodel) const;
    bool is_node(NodeNum node_num) const;  ///< Check if node is stored.
    [[nodiscard]] bool is_node(NodeNum node_num, SubmodelId submodel) const;
    Node get_node_from_node_num(
        NodeNum node_num);  ///< Get node object from node number.
    Node get_node_from_node_num(NodeNum node_num, SubmodelId submodel);
    Node get_node_from_idx(Index idx);  ///< Get node object from idx.

    // TODO: select one I/F num_nodes or get_num_nodes
    Index num_nodes() const;      ///< Number of nodes of the model.
    Index get_num_nodes() const;  ///< Number of nodes of the model.
    Index get_num_diff_nodes()
        const;  ///< Number of diffusive nodes of the model.
    Index get_num_bound_nodes()
        const;  ///< Number of boundary nodes of the model.

    bool is_mapped() const;  ///< Check if the internal node structure has
                             ///< already been mapped.

    /// Changes whenever a node is added, removed or moved. See
    /// _structure_version.
    [[nodiscard]] std::uint64_t structure_version() const noexcept;

    /// User numbers of every node, in internal order. Throws
    /// std::logic_error when a node belongs to a submodel: the numbers alone
    /// do not tell those nodes apart; use node_numbers_sm.
    [[nodiscard]] std::vector<NodeNum> node_numbers() const;

    /// Numbers and submodels of every node, in internal order.
    [[nodiscard]] std::pair<std::vector<NodeNum>, std::vector<SubmodelId>>
    node_numbers_sm() const;

    /// Keys of every node, in internal order. A key identifies a node in
    /// the whole model; a ROOT node's key is its number (see node_key).
    [[nodiscard]] std::vector<NodeKey> node_keys() const;

    /// True when the load (QS, QA, QE, QI or QR) stores one value per node,
    /// false when it is empty and every value reads as zero. False for any
    /// other attribute.
    [[nodiscard]] bool is_load_dense(NodeAttribute attribute) const noexcept;

    /// Sets one attribute of many nodes. Unknown nodes are skipped and
    /// reported; for a node given twice the last value wins. An empty load
    /// stays empty when every value is zero. A sparse attribute is rebuilt
    /// once, dropping values at or below ZERO_THR_ATTR.
    BulkReport set_values(NodeAttribute attribute,
                          std::span<const NodeNum> node_nums,
                          std::span<const double> values);
    /// The same for nodes of one submodel, or of one submodel per node.
    BulkReport set_values(NodeAttribute attribute,
                          std::span<const NodeNum> node_nums,
                          std::span<const double> values, SubmodelId submodel);
    BulkReport set_values(NodeAttribute attribute,
                          std::span<const NodeNum> node_nums,
                          std::span<const double> values,
                          std::span<const SubmodelId> submodels);

    /// Reads one attribute of many nodes into @p values (same length as
    /// @p node_nums). Unknown nodes read as NaN and are reported.
    BulkReport get_values(NodeAttribute attribute,
                          std::span<const NodeNum> node_nums,
                          std::span<double> values) const;
    /// The same for nodes of one submodel, or of one submodel per node.
    BulkReport get_values(NodeAttribute attribute,
                          std::span<const NodeNum> node_nums,
                          std::span<double> values, SubmodelId submodel) const;
    BulkReport get_values(NodeAttribute attribute,
                          std::span<const NodeNum> node_nums,
                          std::span<double> values,
                          std::span<const SubmodelId> submodels) const;

    /// One attribute of every node, in internal order.
    [[nodiscard]] std::vector<double> get_values(NodeAttribute attribute) const;

  private:
    /**
     * Remake the tables that map node numbers -> internal indices, one for
     * ROOT and one per submodel, and mark them valid for the current
     * structure version. Called automatically before a lookup when the
     * structure changed since the last rebuild. It is marked as const
     * because the node structure and the node attributes are not modified;
     * only the mutable table members are.
     */
    void create_node_num_map() const;

    void ensure_node_map() const;
    /// ROOT lookup: the number is the key.
    [[nodiscard]] std::optional<Index> lookup_node_index(
        NodeNum node_num) const {
        return _root_table.find(node_num);
    }
    [[nodiscard]] std::optional<Index> lookup_node_index(
        NodeNum node_num, SubmodelId submodel) const;
    [[nodiscard]] std::optional<Index> lookup_key(NodeKey key) const;
    [[nodiscard]] bool store_key_index(NodeKey key, Index index) const;
    [[nodiscard]] bool shift_boundary_node_indices(Index shift) const;
    void update_map_after_append(char type, std::span<const NodeKey> keys,
                                 bool map_was_valid);
    [[nodiscard]] bool has_node_key(NodeKey key) const;
    /// Key of the node at a valid internal index.
    [[nodiscard]] NodeKey key_at(Index idx) const;
    /// "12" for a ROOT key, "panel:12" for a key of submodel "panel".
    [[nodiscard]] std::string key_label(NodeKey key) const;
    /// Inserts a batch whose entries have the given keys. With
    /// @p keys_are_numbers (a ROOT batch) the keys are the numbers
    /// themselves and must lie in the node number range; otherwise an
    /// invalid entry has a key below MIN_NODE_NUM. @p invalid_message gives
    /// the rejection text of an invalid entry from its batch position.
    BulkReport add_keyed_nodes(
        const NodeBatch& batch, std::span<const NodeKey> keys,
        bool keys_are_numbers,
        const std::function<std::string(std::size_t)>& invalid_message);

    void add_observer(Couplings* couplings) noexcept;
    void remove_observer(Couplings* couplings) noexcept;
    void notify_block_remap(char type, std::span<const Index> old_to_new);
    void notify_single_insertion(char type, Index local_index,
                                 Index old_block_size);

    // Marks the nodes set_types has to move to the other block; entry i is
    // node (node_nums[i], submodels[i]).
    [[nodiscard]] std::vector<std::uint8_t> retype_marks(
        std::span<const NodeNum> node_nums, const SubmodelColumn& submodels,
        char type, BulkReport& report) const;
    BulkReport set_types_sm(std::span<const NodeNum> node_nums, char type,
                            const SubmodelColumn& submodels);
    // Bulk attribute access; index_of(entry) is the internal index of entry
    // `entry`, if it exists, and describe(entry) names it.
    template <typename IndexOf, typename Describe>
    BulkReport set_values_impl(NodeAttribute attribute,
                               std::span<const double> values,
                               const IndexOf& index_of,
                               const Describe& describe);
    template <typename IndexOf, typename Describe>
    BulkReport get_values_impl(NodeAttribute attribute,
                               std::span<double> values,
                               const IndexOf& index_of,
                               const Describe& describe) const;
    BulkReport set_values_sm(NodeAttribute attribute,
                             std::span<const NodeNum> node_nums,
                             std::span<const double> values,
                             const SubmodelColumn& submodels);
    BulkReport get_values_sm(NodeAttribute attribute,
                             std::span<const NodeNum> node_nums,
                             std::span<double> values,
                             const SubmodelColumn& submodels) const;
    // Moves the marked nodes to the other block: the nodes and the coupling
    // matrices are reordered once. Returns how many moved.
    Index apply_retype(std::span<const std::uint8_t> moving, char type);
    // Puts the nodes in the order new_to_old gives (see reorder_storage),
    // the coupling matrices with them; `keys` is the key each node has
    // after the move, in the old internal order.
    void move_nodes(std::span<const NodeKey> keys,
                    std::span<const Index> new_to_old, Index diff_count);
    // Gives every node a new key, in internal order (diffusive, then
    // boundary). The keys must be unique. Nodes and couplings move only
    // when a block is no longer sorted.
    void assign_keys(std::span<const NodeKey> keys);
    // Puts every node and attribute in the order new_to_old gives (the old
    // internal index of each new one), the first diff_count diffusive;
    // `keys` is the old internal order of the node keys.
    void reorder_storage(std::span<const NodeKey> keys,
                         std::span<const Index> new_to_old, Index diff_count);
    // Removes the nodes at internal indices [diff_first, diff_last) and
    // [bound_first, bound_last) (boundary indices counted from the first
    // boundary node), with their couplings.
    void remove_ranges(Index diff_first, Index diff_last, Index bound_first,
                       Index bound_last);

    [[nodiscard]] std::vector<double>* dense_storage(
        NodeAttribute attribute) noexcept;
    [[nodiscard]] const std::vector<double>* dense_storage(
        NodeAttribute attribute) const noexcept;
    [[nodiscard]] std::vector<double>* load_storage(
        NodeAttribute attribute) noexcept;
    [[nodiscard]] const std::vector<double>* load_storage(
        NodeAttribute attribute) const noexcept;
    [[nodiscard]] Eigen::SparseVector<double>* sparse_storage(
        NodeAttribute attribute) noexcept;
    [[nodiscard]] const Eigen::SparseVector<double>* sparse_storage(
        NodeAttribute attribute) const noexcept;
    bool find_node_index(NodeNum node_num, Index& index,
                         const char* error_prefix) const;
    /// Same as find_node_index(node_num, ...) for a node of @p submodel.
    bool find_node_index(NodeNum node_num, SubmodelId submodel, Index& index,
                         const char* error_prefix) const;
    // Accessor helpers. `where...` is the node: a number (ROOT) or a number
    // and a submodel. A missing node gives NaN, false or nullptr and a WARN
    // starting with @p prefix.
    template <typename... Where>
    double resolve_get_dense_attr(const std::vector<double>& storage,
                                  const char* prefix, Where... where) const;
    template <typename... Where>
    bool resolve_set_dense_attr(std::vector<double>& storage, double value,
                                const char* prefix, Where... where) const;
    template <typename... Where>
    double* resolve_get_dense_attr_ref(std::vector<double>& storage,
                                       const char* prefix,
                                       Where... where) const;
    template <typename... Where>
    double resolve_get_sparse_attr(const Eigen::SparseVector<double>& storage,
                                   const char* prefix, Where... where) const;
    template <typename... Where>
    bool resolve_set_sparse_attr(Eigen::SparseVector<double>& storage,
                                 double value, const char* prefix,
                                 Where... where) const;
    template <typename... Where>
    double* resolve_get_sparse_attr_ref(Eigen::SparseVector<double>& storage,
                                        const char* prefix,
                                        Where... where) const;
    template <typename... Where>
    double resolve_get_load_attr(const std::vector<double>& storage,
                                 const char* prefix, Where... where) const;
    template <typename... Where>
    bool resolve_set_load_attr(std::vector<double>& storage, double value,
                               const char* prefix, Where... where) const;
    template <typename... Where>
    double* resolve_get_load_attr_ref(std::vector<double>& storage,
                                      const char* prefix, Where... where) const;
    // An empty load gets one zero per node.
    void make_dense(std::vector<double>& load) const;
    // The five loads, in the order QS, QA, QE, QI, QR.
    [[nodiscard]] std::array<std::vector<double>*, 5> loads() noexcept;
    template <typename... Where>
    std::string resolve_get_literal_attr(
        const Eigen::SparseVector<LiteralString>& storage, const char* prefix,
        Where... where) const;
    template <typename... Where>
    bool resolve_set_literal_attr(Eigen::SparseVector<LiteralString>& storage,
                                  const std::string& value, const char* prefix,
                                  Where... where) const;

    // Insert methods for SparseVectors

    /**
     * Helper method to insert a LiteralString value in the middle of a Sparse
     * vector. The size of the vector is increased by one, and the elements
     * after the inserted one are displaced one position.
     */
    static void insert_displace(Eigen::SparseVector<LiteralString>& sparse,
                                Index index, const LiteralString& string);

    /**
     * Helper method to insert a string value in the middle of a Sparse
     * vector. The size of the vector is increased by one, and the elements
     * after the inserted one are displaced one position.
     */
    static void insert_displace(Eigen::SparseVector<LiteralString>& sparse,
                                Index index, const std::string& string);

    /**
     * Helper method to insert a double value in the middle of a Sparse vector.
     * The size of the vector is increased by one, and the elements after the
     * inserted one are displaced one position.
     */
    static void insert_displace(Eigen::SparseVector<double>& sparse,
                                Index index, double value);

    /**
     * Insert the node given the positions.
     * This is an internal function to be called from
     * add_node. No checks are performed here.
     */
    void add_node_insert_idx(Node& node, Index insert_idx, NodeKey key);
};

}  // namespace pycanha
